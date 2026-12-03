"""Local camera, localization and independent optical return workbench."""

from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import re

from flask import Flask,Response,jsonify,request,send_file,send_from_directory
from werkzeug.exceptions import BadRequest,RequestEntityTooLarge

from . import diagnostics,display,exchange,operations,reporting,teaching
from .native import (InputError,MAX_ZIP,compact_json,float_value,int_value,
                     is_tiff,key_value,npy_bytes,object_value,points)
from .storage import Library,LibraryError,MissingRecord

STATIC = Path(__file__).resolve().parent.parent/"static"
CAPTURE = re.compile(r"^cap-[a-f0-9]{28}$")
RESULT = re.compile(r"^run-[a-f0-9]{28}$")


def _data():
    return object_value(request.get_json(silent=False),"Request body")


def _selection(pattern,value):
    if not isinstance(value,str) or not pattern.fullmatch(value):
        raise InputError("Choose a valid workbench observation or measured finding.")
    return value


def _picture(data):
    return Response(data,mimetype="image/png",headers={"Cache-Control":"no-store"})


def _download(payload,name,kind):
    return send_file(BytesIO(payload),download_name=name,mimetype=kind,as_attachment=True,max_age=0)


def _upload(limit):
    raw = request.files.get("file")
    if raw is None or not raw.filename:
        raise InputError("Choose a native observation or evidence package.")
    payload=raw.stream.read(limit+1)
    if len(payload)>limit:
        raise InputError("The uploaded file exceeds the workbench package limit.")
    return payload


def _number(name,default,maximum=30000):
    value = request.args.get(name,default)
    if type(value) is str and re.fullmatch(r"\d+",value):
        value=int(value)
    return int_value(value,name.replace("_"," ").capitalize(),0,maximum)


def _argfloat(name):
    value = request.args.get(name)
    if value is None or value=="":
        return None
    try:
        return float_value(float(value),name,-100_000_000,100_000_000)
    except ValueError as exc:
        raise InputError(f"{name} needs a finite numerical value.") from exc


def _options(data):
    settings=object_value(data.get("options",{}),"Measurement options")
    try:
        size=len(compact_json(settings))
    except (TypeError,ValueError,RecursionError) as exc:
        raise InputError("Measurement settings must contain finite JSON values.") from exc
    if len(settings)>65 or size>48000:
        raise InputError("Too many measurement parameters were supplied.")
    return settings


def _coords():
    return [_number("column",0,767),_number("row",0,767)]


def frozen(library,identity, *, include_catalog=False):
    item,value,_ = library.result(identity)
    report = item | {"result":value.browser()}
    if include_catalog:
        report["library"]=library.catalog()
    return jsonify(report)


@lru_cache(maxsize=1)
def cover_preview():
    from .native import parse_capture
    item=parse_capture(teaching.capture_bytes("reference"))
    return display.preview_original(item,0)


def create_app(folder=None):
    app=Flask(__name__,static_folder=None)
    app.config["MAX_CONTENT_LENGTH"]=MAX_ZIP+4*1024**2
    library=Library(folder or os.environ.get("EMITTERLEDGER_DATA","data"))
    app.config["EMITTERLEDGER_LIBRARY"]=library

    @app.errorhandler(InputError)
    @app.errorhandler(BadRequest)
    def validation_error(err):
        return jsonify(error=str(err) if isinstance(err,InputError) else "The request needs a valid JSON body."),400

    @app.errorhandler(MissingRecord)
    def missing(err):
        return jsonify(error=str(err.args[0])),404

    @app.errorhandler(LibraryError)
    def internal(err):
        return jsonify(error=str(err)),500

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return jsonify(error="This request exceeds the local observation upload limit."),413

    @app.get("/")
    def home():
        return send_from_directory(STATIC,"index.html")

    @app.get("/static/<path:resource>")
    def static_file(resource):
        return send_from_directory(STATIC,resource,max_age=0)

    @app.get("/preview.png")
    def homepage_preview():
        return _picture(cover_preview())

    @app.get("/health")
    def health():
        return jsonify(status=library.health_check())

    @app.get("/api/library")
    def listing():
        return jsonify(library.catalog() | {
            "samples":teaching.public_scenes(),"operations":operations.public_operations(),
            "diagnostics":diagnostics.public_gates(),
        })

    @app.post("/api/samples")
    def sample():
        selection=key_value(_data().get("id","reference"),"Detector observation")
        metadata,added=library.add_capture(teaching.capture_bytes(selection))
        return jsonify(capture=metadata,added=added)

    @app.post("/api/captures")
    def intake():
        metadata,added=library.add_capture(_upload(MAX_ZIP))
        return jsonify(capture=metadata,added=added),201 if added else 200

    @app.get("/api/captures/<identity>")
    def original_info(identity):
        return jsonify(library.capture_metadata(_selection(CAPTURE,identity)))

    @app.get("/api/captures/<identity>/original")
    def original_file(identity):
        _,_,source=library.capture(_selection(CAPTURE,identity))
        if is_tiff(source):
            return _download(source,f"{identity}.tiff","image/tiff")
        return _download(source,f"{identity}.zip","application/zip")

    @app.get("/api/captures/<identity>/preview.png")
    def original_picture(identity):
        _,capture,_=library.capture(_selection(CAPTURE,identity))
        family=request.args.get("family","camera")
        if family not in ("camera","dark","flat","calibration","fiducials"):
            raise InputError("Choose an available native optical observation.")
        frame=_number("frame",0)
        if request.args.get("mask")=="1":
            return _picture(display.show_mask(capture.frame(frame,family)[1]))
        return _picture(display.preview_original(capture,frame,family,request.args.get("mask")!="0"))

    @app.get("/api/captures/<identity>/plane.npy")
    def original_plane(identity):
        _,capture,_=library.capture(_selection(CAPTURE,identity))
        family=request.args.get("family","camera")
        if family not in ("camera","dark","flat","calibration","fiducials"):
            raise InputError("Choose an available native optical observation.")
        idx=_number("frame",0)
        plane, support=capture.frame(idx,family)
        return _download(npy_bytes(support if request.args.get("mask")=="1" else plane),
                         f"{identity}-{family}-{idx}.npy","application/octet-stream")

    @app.get("/api/captures/<identity>/point")
    def observation_point(identity):
        _,capture,_=library.capture(_selection(CAPTURE,identity))
        frame=_number("frame",0)
        family=request.args.get("family","camera")
        if family not in ("camera","dark","flat","calibration","fiducials"):
            raise InputError("Choose an available native optical observation.")
        return jsonify(reporting.native_point(capture,family,frame,_coords()))

    @app.get("/api/captures/<identity>/trace")
    def observation_trace(identity):
        _,capture,_=library.capture(_selection(CAPTURE,identity))
        family=request.args.get("family","camera")
        data=reporting.trajectory(capture,family,_coords())
        if request.args.get("export")=="csv":
            return _download(reporting.trajectory_csv(data),f"{identity}-{family}-trace.csv","text/csv")
        return jsonify(data)

    @app.get("/api/captures/<identity>/window.zip")
    def window_original(identity):
        _,capture,_=library.capture(_selection(CAPTURE,identity))
        family=request.args.get("family","camera")
        index=_number("frame",0)
        radius=_number("radius",4,32)
        packet=reporting.patch_packet(capture,family,index,_coords(),radius)
        return _download(packet,f"{identity}-{family}-{index}-window.zip","application/zip")

    @app.post("/api/measure")
    def measure():
        data=_data()
        key=key_value(data.get("operation"),"Workbench operation")
        first=_selection(CAPTURE,data.get("capture_id"))
        second_id=data.get("repeat_capture_id")
        if second_id:
            second_id=_selection(CAPTURE,second_id)
        settings=_options(data)
        extras={}
        extra_ids=[]
        if key == "local-anchor-footprint":
            # The dual-zone order optionally binds the adopted split pulse and
            # the swapped independent return as role-tagged originals.
            roles=[]
            for role,field in (("pulse","pulse_capture_id"),("return","return_capture_id")):
                cid=settings.get(field) or data.get(field)
                if cid:
                    cid=_selection(CAPTURE,cid)
                    extras[role]=library.capture(cid)[1]
                    extra_ids.append(cid)
                    roles.append(role)
            settings["source_roles"]=["scene",*roles]
            ids=(first,*extra_ids)
        else:
            ids=(first,second_id) if second_id else (first,)
        existing=library.known_preview(key,ids,settings)
        if existing:
            return frozen(library,existing)
        main=library.capture(first)[1]
        alternate=library.capture(second_id)[1] if second_id else None
        result=operations.measure(key,main,settings,alternate,extras=extras)
        saved=library.add_preview(result,ids)
        return frozen(library,saved["id"])

    @app.get("/api/results/<identity>")
    def result_info(identity):
        return frozen(library,_selection(RESULT,identity))

    @app.post("/api/results/<identity>/save")
    def save(identity):
        payload=_data()
        key=_selection(RESULT,identity)
        library.save(key,payload.get("label"),payload.get("notes"))
        return frozen(library,key,include_catalog=True)

    @app.post("/api/results/<identity>/reproduce")
    def reproduce(identity):
        meta,prior,_=library.result(_selection(RESULT,identity))
        main=library.capture(meta["capture_id"])[1]
        other=library.capture(meta["repeat_capture_id"])[1] if meta["repeat_capture_id"] else None
        if prior.operation == "local-anchor-footprint":
            extras={}
            source_ids=meta.get("source_ids") or [meta["capture_id"]]
            roles=prior.options.get("source_roles") or ["scene","pulse","return"]
            for sid,role in zip(source_ids[1:],roles[1:]):
                extras[role]=library.capture(sid)[1]
            current=operations.measure(prior.operation,main,prior.options,None,extras=extras)
        else:
            current=operations.measure(prior.operation,main,prior.options,other)
        return jsonify(reporting.replay_check(prior,current))

    @app.get("/api/local-anchor/work-card")
    def local_anchor_work_card():
        from .local_anchor import load_shipped_card
        return jsonify(card=load_shipped_card())

    @app.get("/api/results/<identity>/image/<layer>")
    def result_map(identity,layer):
        _,result,_=library.result(_selection(RESULT,identity))
        image=result.layer(key_value(layer,"Measurement image"))
        return _picture(display.png_image(display.paint(image,_argfloat("min"),_argfloat("max"),
                                                       request.args.get("palette"))))

    @app.get("/api/results/<identity>/point/<layer>")
    def result_point(identity,layer):
        _,result,_=library.result(_selection(RESULT,identity))
        screen=result.layer(key_value(layer,"Measurement image"))
        x,y=points(_coords(),screen.values.shape,"Measurement pixel")
        return jsonify({"layer":layer,"column":x,"row":y} | screen.point(x,y))

    @app.get("/api/results/<identity>/pixels/<layer>")
    def pixel_export(identity,layer):
        _,result,_=library.result(_selection(RESULT,identity))
        frame=result.layer(key_value(layer,"Measurement image"))
        region=None
        if request.args.get("box"):
            numbers=request.args["box"].split(",")
            if len(numbers)!=4 or any(not re.fullmatch(r"\d+",one) for one in numbers):
                raise InputError("The pixel export box is left,top,right,bottom.")
            region=[int(one) for one in numbers]
        return _download(reporting.layer_pixels(frame,region),f"{identity}-{layer}.csv","text/csv")

    @app.post("/api/results/<identity>/profile/<layer>")
    def profile(identity,layer):
        _,result,_=library.result(_selection(RESULT,identity))
        frame=result.layer(key_value(layer,"Measurement image"))
        data=_data()
        pitch=data.get("pitch_mm")
        if pitch is not None:
            pitch=float_value(pitch,"Independent pitch of the derived grid",1e-8,1000.)
        row=reporting.layer_profile(frame,data.get("start"),data.get("end"),pitch)
        if data.get("download") is True:
            return _download(reporting.profile_table(row),f"{identity}-profile.csv","text/csv")
        return jsonify(row)

    @app.get("/api/results/<identity>/report.csv")
    def result_report(identity):
        _,result,_=library.result(_selection(RESULT,identity))
        return _download(reporting.domain_csv(result),f"{identity}-report.csv","text/csv")

    @app.get("/api/results/<identity>/values.zip")
    def result_arrays(identity):
        _,_,data=library.result(_selection(RESULT,identity))
        return _download(data,f"{identity}-values.zip","application/zip")

    @app.get("/api/results/<identity>/evidence.zip")
    def result_evidence(identity):
        meta,result,blob=library.result(_selection(RESULT,identity))
        paths=list(meta.get("source_ids") or [meta["capture_id"]])
        if not meta.get("source_ids") and meta["repeat_capture_id"]:
            paths.append(meta["repeat_capture_id"])
        originals=[library.capture(key)[2] for key in paths]
        content=exchange.package(meta,result,blob,originals)
        return _download(content,f"{identity}-evidence.zip","application/zip")

    @app.post("/api/exchange/inspect")
    def evidence_preview():
        return jsonify(exchange.inspect_evidence(_upload(exchange.MAX_EXCHANGE)).public())

    @app.post("/api/exchange/restore")
    def evidence_restore():
        bundle=exchange.inspect_evidence(_upload(exchange.MAX_EXCHANGE))
        meta,exists=library.restore(bundle)
        return jsonify(result=meta,already_present=exists,replay=bundle.replay,library=library.catalog())
    return app


if __name__=="__main__":
    create_app().run(host=os.environ.get("EMITTERLEDGER_BIND","0.0.0.0"),
                     port=int(os.environ.get("PORT","8080")),threaded=True)
