"""Local transactional storage for immutable capture bytes and review results."""

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import sqlite3

from .layers import SOURCE_COUNT_VERSION, unpack_analysis
from .native import InputError, compact_json, digest, parse_capture, read_json, string_value


DB_NAME = "emitterledger.sqlite"
SOFT_LIMIT_TRIALS = 24
MAX_LIBRARY_BYTES = 760 * 1024**2
MAX_CAPTURES = 90
MAX_SAVED = 150


class MissingRecord(KeyError):
    pass


class LibraryError(RuntimeError):
    pass


def current_time():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def recipe_id(operation, captures, options):
    signature = {"operation":operation,"sources":list(captures),"options":options}
    if operation == "split":
        signature["engine"] = SOURCE_COUNT_VERSION
    try:
        return "run-" + digest(compact_json(signature))[:28]
    except (TypeError, ValueError, RecursionError) as exc:
        raise InputError("The result options must contain bounded JSON values.") from exc


def capture_id(capture):
    return "cap-" + capture.input_hash[:28]


@lru_cache(maxsize=2)
def _load_capture(data):
    return parse_capture(data)


@lru_cache(maxsize=4)
def _load_analysis(content):
    return unpack_analysis(content)


DATABASE = """
CREATE TABLE IF NOT EXISTS capture (
    id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL UNIQUE,
    added_at TEXT NOT NULL,
    title TEXT NOT NULL,
    payload BLOB NOT NULL,
    description BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS run (
    id TEXT PRIMARY KEY,
    capture_a TEXT NOT NULL REFERENCES capture(id),
    capture_b TEXT REFERENCES capture(id),
    operation TEXT NOT NULL,
    stage TEXT NOT NULL CHECK(stage IN ('preview','saved')),
    created_at TEXT NOT NULL,
    touched_at TEXT NOT NULL,
    saved_at TEXT,
    label TEXT,
    notes TEXT,
    archive_kind TEXT,
    sha256 TEXT NOT NULL,
    options BLOB NOT NULL,
    payload BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS run_capture_refs ON run(capture_a, capture_b);
CREATE INDEX IF NOT EXISTS run_recent ON run(stage, touched_at DESC);
"""


class Library:
    def __init__(self, root):
        folder = Path(root)
        folder.mkdir(parents=True,exist_ok=True)
        self.path = folder/DB_NAME
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(DATABASE)
            self._migrate(db)

    @staticmethod
    def _migrate(db):
        columns = {row["name"] for row in db.execute("PRAGMA table_info(run)")}
        if "source_ids" not in columns:
            # Multi-original orders (scene + pulse + return) keep every bound
            # capture identity in recipe order; capture_a/capture_b stay as the
            # first two bindings for the legacy single-comparison views.
            db.execute("ALTER TABLE run ADD COLUMN source_ids BLOB")

    @contextmanager
    def connect(self, writing=False):
        db = sqlite3.connect(self.path,timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            if writing:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if writing:
                db.commit()
        except BaseException:
            if writing:
                db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _capt_meta(row):
        return read_json(row["description"]) | {"id":row["id"],"added_at":row["added_at"]}

    @staticmethod
    def _run_meta(row):
        if row["source_ids"]:
            source_ids = read_json(row["source_ids"])
        else:
            source_ids = [row["capture_a"]] + ([row["capture_b"]] if row["capture_b"] else [])
        return {"id":row["id"],"operation":row["operation"],"capture_id":row["capture_a"],
                "repeat_capture_id":row["capture_b"],"source_ids":source_ids,
                "status":row["stage"],
                "created_at":row["created_at"],"touched_at":row["touched_at"],
                "saved_at":row["saved_at"],"label":row["label"],"notes":row["notes"],
                "archive_kind":row["archive_kind"],"sha256":row["sha256"],
                "options":read_json(row["options"])}

    @staticmethod
    def _fetch_capture(db, identity):
        row = db.execute("SELECT * FROM capture WHERE id=?",(identity,)).fetchone()
        if row is None:
            raise MissingRecord("The selected capture is no longer in this library.")
        return row

    @staticmethod
    def _fetch_run(db, identity):
        row = db.execute("SELECT * FROM run WHERE id=?",(identity,)).fetchone()
        if row is None:
            raise MissingRecord("The workbench result is unavailable. Run the operation again.")
        return row

    def catalog(self):
        with self.connect() as db:
            captures = db.execute("SELECT id, added_at, description FROM capture ORDER BY added_at DESC, title, id").fetchall()
            saved = db.execute("""SELECT id,capture_a,capture_b,source_ids,operation,stage,created_at,touched_at,
                                 saved_at,label,notes,archive_kind,sha256,options
                                 FROM run WHERE stage='saved' ORDER BY saved_at DESC,id""").fetchall()
        return {"captures":[self._capt_meta(row) for row in captures],
                "saved":[self._run_meta(row) for row in saved]}

    def health_check(self):
        with self.connect() as db:
            db.execute("SELECT 1 FROM capture LIMIT 1").fetchone()
        return "ready"

    def _assert_capacity(self, db, incoming):
        bytes_used = db.execute("""SELECT coalesce((SELECT sum(length(payload)) FROM capture),0)
                                  + coalesce((SELECT sum(length(payload)) FROM run),0)""").fetchone()[0]
        if int(bytes_used) + incoming > MAX_LIBRARY_BYTES:
            raise InputError("The local library reached its observation storage budget.")

    def _add_capture(self, db, original, capture):
        identity = capture_id(capture)
        row = db.execute("SELECT id, description, added_at, sha256 FROM capture WHERE id=?",(identity,)).fetchone()
        if row:
            if row["sha256"] != capture.input_hash:
                raise LibraryError("Two inputs conflict in the capture identity index.")
            return self._capt_meta(row),False
        if db.execute("SELECT count(*) FROM capture").fetchone()[0] >= MAX_CAPTURES:
            raise InputError("The library reached the local capture limit.")
        self._assert_capacity(db,len(original))
        raw = compact_json(capture.public())
        added_at = current_time()
        db.execute("INSERT INTO capture VALUES (?, ?, ?, ?, ?, ?)",
                   (identity,capture.input_hash,added_at,capture.title,original,raw))
        return capture.public() | {"id":identity,"added_at":added_at},True

    def add_capture(self, original):
        capture = _load_capture(original)
        with self.connect(writing=True) as db:
            return self._add_capture(db,original,capture)

    def capture(self, identity):
        with self.connect() as db:
            row = self._fetch_capture(db,identity)
        payload = row["payload"]
        if digest(payload) != row["sha256"]:
            raise LibraryError("The saved capture no longer matches its original digest.")
        return self._capt_meta(row),_load_capture(payload),payload

    def capture_metadata(self, identity):
        with self.connect() as db:
            row = db.execute("SELECT id, added_at, description FROM capture WHERE id=?",(identity,)).fetchone()
        if row is None:
            raise MissingRecord("The selected capture is no longer in this library.")
        return self._capt_meta(row)

    @staticmethod
    def _oldest_previews(db):
        return db.execute("""SELECT id FROM run WHERE stage='preview' ORDER BY touched_at DESC, id DESC
                            LIMIT -1 OFFSET ?""",(SOFT_LIMIT_TRIALS-1,)).fetchall()

    def _insert_preview(self, db, identity, result, ids, packet):
        for row in self._oldest_previews(db):
            db.execute("DELETE FROM run WHERE id=? AND stage='preview'",(row["id"],))
        self._assert_capacity(db,len(packet))
        stamp = current_time()
        main = ids[0]
        related = ids[1] if len(ids) == 2 else None
        db.execute("""INSERT INTO run (id,capture_a,capture_b,operation,stage,created_at,touched_at,
                   sha256,options,payload,source_ids) VALUES (?, ?, ?, ?, 'preview', ?, ?, ?, ?, ?, ?)""",
                   (identity,main,related,result.operation,stamp,stamp,digest(packet),
                    compact_json(result.options),packet,compact_json(list(ids))))
        return self._fetch_run(db,identity)

    @staticmethod
    def _verify_input_binding(db, result, captures):
        if len(captures) != len(result.input_hashes) or not (1 <= len(captures) <= 6):
            raise LibraryError("The result does not bind the expected number of originals.")
        rows = [db.execute("SELECT sha256 FROM capture WHERE id=?",(one,)).fetchone() for one in captures]
        if any(row is None for row in rows):
            raise MissingRecord("A required result capture is unavailable.")
        source = tuple(row["sha256"] for row in rows)
        if source != result.input_hashes:
            raise LibraryError("The result original hashes do not match the selected capture IDs.")

    def add_preview(self, result, captures):
        identity = recipe_id(result.operation,result.input_hashes,result.options)
        with self.connect() as db:
            old = db.execute("SELECT id FROM run WHERE id=?",(identity,)).fetchone()
        packet = None if old else result.pack()
        with self.connect(writing=True) as db:
            self._verify_input_binding(db,result,captures)
            old = db.execute("SELECT id FROM run WHERE id=?",(identity,)).fetchone()
            if old:
                db.execute("UPDATE run SET touched_at=? WHERE id=?",(current_time(),identity))
                return self._run_meta(self._fetch_run(db,identity))
            if packet is None:
                packet = result.pack()
            return self._run_meta(self._insert_preview(db,identity,result,captures,packet))

    def result(self, identity):
        with self.connect() as db:
            row = self._fetch_run(db,identity)
        packet = row["payload"]
        if digest(packet) != row["sha256"]:
            raise LibraryError("The result no longer matches its saved digest.")
        return self._run_meta(row), _load_analysis(packet), packet

    def known_preview(self, operation, capture_ids, options):
        with self.connect() as db:
            hashes = tuple(self._fetch_capture(db,identity)["sha256"] for identity in capture_ids)
            identity = recipe_id(operation,hashes,options)
            row = db.execute("SELECT id FROM run WHERE id=?",(identity,)).fetchone()
        return identity if row else None

    def save(self, identity, label, notes=None):
        label = string_value(label,"Saved result name",95)
        if notes is not None and notes != "":
            notes = string_value(notes,"Review notes",400)
        with self.connect(writing=True) as db:
            row = self._fetch_run(db,identity)
            if row["stage"] == "saved":
                if row["label"] != label or (row["notes"] or "") != (notes or ""):
                    raise InputError("The frozen result already has a different saved label or note.")
                return self._run_meta(row)
            self._mark_saved(db,identity,label,notes,"workbench")
            return self._run_meta(self._fetch_run(db,identity))

    @staticmethod
    def _mark_saved(db, identity, label, notes, provenance):
        saved_total = db.execute("SELECT count(*) FROM run WHERE stage='saved'").fetchone()[0]
        if saved_total >= MAX_SAVED:
            raise InputError("The library reached the local saved-review limit.")
        now = current_time()
        db.execute("""UPDATE run SET stage='saved', saved_at=?, touched_at=?,label=?,notes=?,archive_kind=?
                   WHERE id=?""",(now,now,label,notes,provenance,identity))

    def restore(self, archived):
        restored = archived.analysis
        label = string_value(archived.label,"Archived saved result name",95)
        notes = archived.notes
        if notes:
            notes = string_value(notes,"Archived notes",400)
        identity = recipe_id(restored.operation,restored.input_hashes,restored.options)
        with self.connect(writing=True) as db:
            inputs = [self._add_capture(db,raw,capture)[0]["id"]
                      for capture,raw in zip(archived.captures,archived.capture_bytes)]
            self._verify_input_binding(db,restored,inputs)
            row = db.execute("SELECT * FROM run WHERE id=?",(identity,)).fetchone()
            reused = row is not None
            if reused and row["sha256"] != digest(archived.analysis_bytes):
                raise InputError("This library has different saved bytes for the same recipe.")
            if not reused:
                row = self._insert_preview(db,identity,restored,inputs,archived.analysis_bytes)
            if row["stage"] != "saved":
                self._mark_saved(db,identity,label,notes,"verified archive")
                row = self._fetch_run(db,identity)
            return self._run_meta(row),reused
