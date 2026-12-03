"""Observed image measurements and their corresponding normal evidence layers."""

from dataclasses import dataclass
from types import MappingProxyType
import numpy as np

from . import aperture,cadence,detector,diagnostics,drift,events,footprint,local_anchor,localize,psf,resolution,shape_reference
from .layers import Analysis,Layer,Reason,SOURCE_COUNT_VERSION
from .native import InputError,float_value,int_value,object_value

VERSION="emitterledger-optics/1.0"


def metric(label,value,unit):
    return {"label":label,"value":value.item() if isinstance(value,np.generic) else value,"unit":unit}


def raster(key,title,unit,values,*,palette="magnitude",valid=None,limits=None):
    value=np.asarray(values,dtype=float)
    supported=np.isfinite(value)
    if valid is not None:
        supported &= valid
    domain=value[supported]
    if limits is None:
        if palette=="diverging":
            edge=max(1e-6,float(np.quantile(np.abs(domain),.985)) if len(domain) else .1)
            limits=(-edge,edge)
        else:
            lo,hi=np.quantile(domain,[.008,.992]) if len(domain) else (0.,1.)
            limits=(float(lo),float(max(hi,lo+1e-6)))
    flags=np.where(supported,0,int(Reason.MISSING_FRAME))
    return Layer.build(key,title,unit,palette,value,flags,limits)


def raw_plane(capture,index,family="camera"):
    raw,support=capture.frame(index,family)
    return raster("original","Original retained detector plane","ADU",raw,palette="gray",valid=support)


def support_layer(values):
    return raster("source-support","Independent detector support","observed",values,
                  palette="zones",limits=(0,1))


def camera_overview(capture,settings,other):
    family=settings.get("family","camera")
    if family not in ("camera","dark","flat","calibration","fiducials"):
        raise InputError("Choose an available original optical channel.")
    index=detector.family_number(capture,settings,family)
    raw,available=capture.frame(index,family)
    potential=raw[available]
    report={"source_clock":capture.clock(family,index),"movie_original_counters":detector.time_rows(capture),
            "capture":capture.public(),"source_channel":family,"masked_pixels":int((~available).sum()),
            "saturated_pixels":int(np.count_nonzero(potential>=capture.sensor.get("ceiling_adu",65535.))),
            "source_quantiles_adu":np.quantile(potential,[0.,.5,.95,1.]).tolist() if len(potential) else [],
            "primary_metric":metric("Original supported pixels",int(available.sum()),"pixels")}
    return (raw_plane(capture,index,family),support_layer(available)),report


def qualify_detector(capture,settings,other):
    model=detector.calibrate(capture,settings)
    image,report=detector.gain_audit(capture,model,settings)
    unit=report["measurement_unit"]
    views=(
        raster("calibrated","Independent calibrated response",unit,image.values,valid=image.usable),
        raster("dark-offset","Observed dark baseline","ADU",model.dark,valid=model.dark_support),
        raster("relative-gain","Independent relative flat","ratio",model.flat-1,valid=model.flat_support,palette="diverging"),
        raster("native-uncertainty","Signal variance","measurement units squared",image.variances,valid=image.usable),
    )
    report["primary_metric"]=metric("Pixels with usable response",report["calibrated_pixels"],"pixels")
    return views,report


def _sparse(shape,positions,values):
    pixels=np.full(shape,np.nan)
    for (x,y),amount in zip(positions,values):
        if amount is None:
            continue
        col,row=int(round(x)),int(round(y))
        if 0<=col<shape[1] and 0<=row<shape[0]:
            pixels[row,col]=amount
    return pixels


def candidate_search(capture,settings,other):
    index=detector.family_number(capture,settings)
    model=detector.calibrate(capture,settings)
    camera=detector.observe(capture,model,index)
    table,scores,regional,noise=localize.discover(camera,settings)
    marks=_sparse(capture.shape,[(row.column,row.row) for row in table],[row.significance for row in table])
    views=(
        raster("candidate-snr","Qualified point candidates","SNR",marks),
        raster("search-signal","Measured local signal score","SNR",scores,valid=camera.usable),
        raster("local-background","Estimated original local background","measurement units",regional,valid=camera.usable),
        raw_plane(capture,index),
    )
    return views,{"frame_clock":capture.clock("camera",index),"candidate_table":[row.public() for row in table],
                  "detector_background_scatter":noise,"primary_metric":metric("Native candidate points",len(table),"spots")}


def spot_fit(capture,settings,other):
    index=detector.family_number(capture,settings)
    model=detector.calibrate(capture,settings)
    camera,fits,missing,_,_=localize.localize_frame(capture,model,index,settings)
    precisions=[(row.sources[0].nsx+row.sources[0].nsy)/2 for row in fits]
    location=[(row.sources[0].x,row.sources[0].y) for row in fits]
    precision_map=_sparse(capture.shape,location,precisions)
    intensities=_sparse(capture.shape,location,[row.sources[0].intensity for row in fits])
    spread=np.median(precisions)*(capture.pitch or 1.) if len(precisions) else None
    layers=(
        raster("position-precision","Local position precision","px",precision_map),
        raster("point-strength","Supported fitted spot signal","measurement units",intensities),
        raw_plane(capture,index),
    )
    if fits:
        main=fits[0]
        layers+=(raster("fit-residual","Residual in first qualified fitting window","measurement units",main.residual,palette="diverging"),)
    return layers,{"frame_clock":capture.clock("camera",index),"qualified_points":len(fits),"positions":[row.public(capture.pitch) for row in fits],
                   "refused_windows":missing,"fit_uses_original_valid_pixels":True,
                   "primary_metric":metric("Median one-axis position precision",spread,"nm" if capture.pitch else "px")}


def _choose_seed(value,label,shape):
    if not isinstance(value,list) or len(value)!=2:
        raise InputError(f"{label} needs detector column and row.")
    return (float_value(value[0],label+" column",0.,float(shape[1]-1)),
            float_value(value[1],label+" row",0.,float(shape[0]-1)))


def split_emitters(capture,settings,other):
    index=detector.family_number(capture,settings)
    model=detector.calibrate(capture,settings)
    camera=detector.observe(capture,model,index)
    seed=settings.get("seed_position")
    if seed is None:
        candidates,_,_,_=localize.discover(camera,settings)
        if not candidates:
            raise InputError("No original source candidate is available for the model comparison.")
        seed=[int(candidates[0].column),int(candidates[0].row)]
    first=_choose_seed(seed,"First emitter seed",capture.shape)
    second=settings.get("second_seed")
    second=_choose_seed(second,"Second emitter seed",capture.shape) if second is not None else None
    chosen,report=localize.compare_pair(camera,*first,settings,second)
    maps=(raster("residual-single","One-source residual","measurement units",report["single"].residual,palette="diverging"),
          raster("residual-pair","Two-source residual","measurement units",report["pair"].residual,palette="diverging"),
          raw_plane(capture,index))
    if chosen:
        maps=(raster("emission-model","Adopted local optical model","measurement units",chosen.predicted),)+maps
    return maps,{"frame_clock":capture.clock("camera",index),"pair_separation_px":report["pair_separation_px"],
                  "pair_bic_advantage":report["pair_bic_advantage"],
                  "adopted_model":chosen.public(capture.pitch) if chosen else None,
                  "adoption_status":"Original support qualifies a model" if chosen else "Neither candidate qualifies",
                  "original_window":list(report["single"].window.bounding()),
                  "single_candidate_model":report["single"].public(capture.pitch),
                  "paired_candidate_model":report["pair"].public(capture.pitch),
                  "primary_metric":metric("Supported source count in window",report["adopted_sources"],"sources")}


def optical_model(capture,settings,other):
    data=other or capture
    model=psf.calibrate(data,detector.calibrate(data,settings),settings)
    report=psf.review_model(model,settings)
    lines=(raster("width-curve","Calibrated X and Y optical widths","px",
                  np.vstack((model.sampled_x,model.sampled_y)),palette="magnitude"),
           raster("axial-separation","Signed optical asymmetry","px",
                  (model.sampled_x-model.sampled_y)[None,:],palette="diverging"),
           raw_plane(data,0,"calibration"))
    report["psf_calibration_source"]=data.input_hash
    report["primary_metric"]=metric("Held-out axial RMS",report["independent_depth_rmse_nm"],"nm")
    return lines,report


def depth_map(capture,settings,other):
    index=detector.family_number(capture,settings)
    main=detector.calibrate(capture,settings)
    optical=other or capture
    if optical.pitch!=capture.pitch:
        raise InputError("The focal standards and sample must use the same native object scale.")
    calibrated=psf.calibrate(optical,detector.calibrate(optical,settings),settings)
    rows,rejected,z,error=psf.read_axial_frame(capture,main,index,settings,calibrated)
    depth=psf.review_model(calibrated,settings)
    possible=sum(row["z_nm"] is not None for row in rows)
    return (raster("signed-depth","Signed localized depth","nm",z,palette="diverging"),
            raster("depth-uncertainty","Conditional axial uncertainty","nm",error),raw_plane(capture,index)),           {"frame_clock":capture.clock("camera",index),"classified_points":rows,"unusable_positions":rejected,
            "calibration":depth,"calibration_source":optical.input_hash,
            "primary_metric":metric("Spots with signed calibrated depth",possible,"spots")}


def fixed_mark_motion(capture,settings,other):
    model=drift.history(capture,detector.calibrate(capture,settings),settings)
    along,across,history=drift.history_maps(model,capture.shape)
    report=model.public()
    report["primary_metric"]=metric("Camera exposures with usable motion reference",report["camera_frames_with_reference"],"frames")
    return (raster("motion-x","Observed optical motion in X","px",along,palette="diverging"),
            raster("motion-y","Observed optical motion in Y","px",across,palette="diverging"),
            raster("motion-time","Native linked X, Y and independent residual","px",history,palette="diverging"),
            raw_plane(capture,0,"fiducials")),report


def fixed_mark_footprint(capture,settings,other):
    calibration=detector.calibrate(capture,settings)
    history=drift.history(capture,calibration,settings)
    view=footprint.coverage(capture,history,settings)
    report=view.information
    missing=np.isfinite(view.source)
    layers=(
        raster("reference-footprint","Reference coverage by measured support","qualification code",view.categories,
               palette="zones",limits=(0,7)),
        raster("nearest-reference","Maximum nearest-mark distance across brackets","specimen px",view.distances),
        raster("accepted-camera","Original camera on independently accepted area","ADU",view.qualified,palette="gray"),
        raster("source-camera","Original camera frame and raw support","ADU",view.source,palette="gray",valid=missing),
        raster("coverage-series","Geometric and independently qualified fractions","fraction",view.temporal,limits=(0,1)),
    )
    return layers,report | {"primary_metric":metric("Native pixels with independently witnessed coordinates",
                                                    report["qualified_pixels"],"pixels")}


def _oversampling(capture,settings):
    max_scale=min(6,768//max(capture.shape))
    return int_value(settings.get("oversample",min(3,max_scale)),"Output grid oversampling",1,max_scale)


def single_event_map(capture,settings,other):
    seen=events.sample(capture,detector.calibrate(capture,settings),settings)
    sampling=_oversampling(capture,settings)
    energy=events.events_map(capture.shape,seen.events,sampling,"signal")
    count=events.events_map(capture.shape,seen.events,sampling)
    report=events.scout_summary(seen) | {"output_grid_pitch":(capture.pitch or 1.)/sampling,
             "output_coordinate_unit":seen.coordinate_unit,
             "primary_metric":metric("Total independently localized exposure events",len(seen.events),"events")}
    return (raster("events","Observed localizations splatted on object grid","event mass",count),
            raster("event-signal","Sum of fitted optical signals","measurement units",energy)),report


def repeated_identities(capture,settings,other):
    scout=events.sample(capture,detector.calibrate(capture,settings),settings)
    assigned=events.association(scout,settings)
    requested=int_value(settings.get("minimum_reobservations",2),"Minimum reobservations to qualify a site",1,50)
    kept=tuple(row for row in assigned if len(row.detections)>=requested)
    scale=_oversampling(capture,settings)
    view=events.identity_map(capture.shape,kept,scale)
    locations=events.events_map(capture.shape,scout.events,scale)
    report=events.scout_summary(scout) | {
        "qualified_identities":len(kept),"unqualified_hypotheses":len(assigned)-len(kept),
        "site_summary":[{key:value for key,value in events.public_track(row,capture.pitch).items()
                         if key!="observations"} for row in kept[:500]],
        "observed_identity_events":events.long_table(kept,capture.pitch),"grid_pitch":(capture.pitch or 1.)/scale,
        "primary_metric":metric("Stationary hypotheses with repeated evidence",len(kept),"sites"),
        "interpretation":"Repeated position and admissible dark gap support a stationary identity hypothesis."}
    if other is not None:
        if capture.input_hash==other.input_hash or capture.pitch!=other.pitch or capture.shape!=other.shape:
            raise InputError("Use a separately observed return on the same calibrated detector grid.")
        first_field,last_field=capture.info.get("field_id"),other.info.get("field_id")
        if first_field is not None and last_field is not None and first_field!=last_field:
            raise InputError("The identity comparison observes a different marked field.")
        second=events.sample(other,detector.calibrate(other,settings),settings)
        linked=events.association(second,settings)
        keep_second=tuple(row for row in linked if len(row.detections)>=requested)
        report["independent_return"]=events.compare_return(kept,keep_second,settings)
    return (raster("identities","Supported stationary optical sites","site mass",view),
            raster("all-event-mass","All admitted optical events","event mass",locations)),report


def independent_resolution(capture,settings,other):
    settings=settings | {"oversample":_oversampling(capture,settings)}
    result=resolution.qualify(capture,other,detector.calibrate(capture,settings),settings)
    report=result.chart
    return (raster("independent-frc","Fourier shell correlation","ratio",result.correlation,palette="diverging",limits=(-1,1)),
            raster("visit-a","First visit localization grid","event mass",result.first),
            raster("visit-b","Independent return localization grid","event mass",result.repeat),
            raster("cross-power","Signed independent cross power","log power",result.log_cross,palette="diverging"),
            raster("mean-power","Mean independent Fourier energy","log power",result.log_auto)),           report | {"primary_metric":metric("Independent spatial resolution",report["estimated_resolution"],report["coordinate_unit"])}


def detector_diagnostics(capture,settings,other):
    views,values=diagnostics.inspect(capture,settings,other)
    return views,values | {"primary_metric":metric("Supported diagnostic pixels",values["original_support_pixels"],"pixels")}


def inspect_cadence(capture,settings,other):
    activity,bounds,report=cadence.analyse(capture,detector.calibrate(capture,settings),settings)
    views=(raster("activity","Observed active and absent samples","recorded activity",activity,
                  palette="zones",limits=(0,1)),
           raster("gap-bounds","Conditional optical gap bounds","fraction",bounds,limits=(0,1)))
    return views,report | {"primary_metric":metric("Intervals with measured dark samples",
                                                   report["supported_intervals"],"intervals")}


def empirical_psf(capture,settings,other):
    selected=other or capture
    values,residual,coverage,info=shape_reference.compare(selected,detector.calibrate(selected,settings),settings)
    views=(raster("empirical-kernel","Measured point-spread kernel","fraction",values),
           raster("profile-residual","Empirical minus Gaussian point-spread kernel","fraction",residual,palette="diverging"),
           raster("kernel-coverage","Independent kernel support count","exposures",coverage))
    return views,info | {"primary_metric":metric("Empirical 80% encircled radius",info["empirical_80_percent_radius_px"],"px")}


def aperture_series(capture,settings,other):
    calibration=detector.calibrate(capture,settings)
    region,rows,report=aperture.traces(capture,calibration,settings)
    return (raster("aperture-region","Native reference aperture and background ring","selection",region,
                   palette="zones",limits=(0,2)),
            raster("aperture-series","Original measured aperture events, median and sigma","measurement units",rows,
                   palette="diverging")),report | {"primary_metric":metric("Supported aperture exposures",
                                                                            report["valid_exposure_count"],"frames")}


@dataclass(frozen=True)
class Operation:
    label: str
    group: str
    handle: object
    needs: tuple=()
    second: str="none"


OPERATIONS=MappingProxyType({
    "original":Operation("Inspect original detector frames","Capture",camera_overview),
    "detector-calibration":Operation("Calibrate dark and flat independently","Capture",qualify_detector,
                                     ("dark","flat","flat_level")),
    "candidates":Operation("Find significant optical point candidates","Localize",candidate_search),
    "precision":Operation("Fit subpixel positions and precision","Localize",spot_fit),
    "split":Operation("Compare one or two physical point sources","Localize",split_emitters),
    "psf":Operation("Fit the independent point-spread sweep","Calibrate",optical_model,("calibration_sites",),"optional"),
    "depth":Operation("Estimate signed optical depth","Calibrate",depth_map,("calibration_sites",),"optional"),
    "drift":Operation("Transfer coordinates from stationary marks","Calibrate",fixed_mark_motion,("fiducial_sites",)),
    "reference-footprint":Operation("Qualify the spatial reference footprint","Calibrate",fixed_mark_footprint,
                                   ("fiducial_sites","fiducial_clock","camera_clock")),
    "local-anchor-footprint":Operation("Qualify dual-zone local anchor footprint","Calibrate",
                                       local_anchor.run_order,(),"none"),
    "empirical-psf":Operation("Compare the measured point-spread kernel","Calibrate",empirical_psf,("calibration_sites",),"optional"),
    "events":Operation("Map admitted optical point events","Review",single_event_map),
    "aperture-trace":Operation("Read the native point aperture trace","Review",aperture_series),
    "identities":Operation("Associate repeated stationary point evidence","Review",repeated_identities,(),"optional"),
    "cadence":Operation("Inspect sampled optical activity intervals","Review",inspect_cadence,("camera_clock",)),
    "resolution":Operation("Verify independent spatial resolution","Review",independent_resolution,(),"required"),
    "diagnostics":Operation("Inspect native detector data quality","Capture",detector_diagnostics,(),"optional"),
})


def public_operations():
    return [{"id":key,"name":item.label,"category":item.group,"second":item.second,"needs":list(item.needs)}
            for key,item in OPERATIONS.items()]


def measure(operation,capture,options,other=None,extras=None):
    spec=OPERATIONS.get(operation)
    if spec is None:
        raise InputError("Choose a supported workbench measurement.")
    options=object_value(options,"Measurement settings")
    if operation == local_anchor.OPERATION:
        # The dual-zone order binds the scene calibration original plus the
        # adopted split pulse and handover return as role-tagged captures.
        return local_anchor.run_order(capture,options,extras or {})
    if spec.second=="required" and other is None:
        raise InputError("Choose a second observation with independent original bytes.")
    if spec.second=="none" and other is not None:
        raise InputError("This operation uses one original observation.")
    required=other if operation in {"psf","depth","empirical-psf"} and other is not None else capture
    if any(required.array(name) is None for name in spec.needs):
        raise InputError("The selected observation lacks the independent calibration originals required for this measurement.")
    planes,details=spec.handle(capture,options,other)
    hashes=(capture.input_hash,other.input_hash) if other else (capture.input_hash,)
    sources=[capture.public()]+([other.public()] if other else [])
    report={"title":spec.label,"acquisition_provenance":sources,"measurement_units_from_originals":True,**details}
    version=SOURCE_COUNT_VERSION if operation=="split" else VERSION
    return Analysis(operation,version,hashes,options,report,tuple(planes))
