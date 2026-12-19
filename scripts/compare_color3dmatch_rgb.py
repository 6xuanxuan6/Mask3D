"""Compare fixed-gray RGB with measured RGB on identical Color3DMatch fragments."""
import argparse
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES","GPU-cd0d96fc-9db9-b42f-549e-e939b4327f13")
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
sys.path.insert(0,str(PROJECT/"scripts"))
import infer_predator_3dmatch as api
np,torch,ME=api.np,api.torch,api.ME
PlyData,PlyElement=api.PlyData,api.PlyElement
exports=api.export_tools
EXPECTED_SHA256="6a0c4347616a27348bed32ff1ae225cab0087e0a0148f36d1023ca2d46f82534"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare(points,source_rgb,unit_rgb,mode,alias):
    folder=PROJECT/"data/processed/color3dmatch_comparison"/mode/alias
    folder.mkdir(parents=True,exist_ok=True)
    visual=np.rint(np.clip(unit_rgb,0,1)*255).astype(np.uint8)
    original=np.rint(np.clip(source_rgb,0,1)*255).astype(np.uint8)
    vertex=np.empty(len(points),dtype=[
        ("x","<f8"),("y","<f8"),("z","<f8"),
        ("red","u1"),("green","u1"),("blue","u1"),("alpha","u1"),
        ("original_red","u1"),("original_green","u1"),("original_blue","u1"),
        ("source_index","<u4"),
    ])
    for column,name in enumerate(("x","y","z")): vertex[name]=points[:,column]
    for column,name in enumerate(("red","green","blue")):
        vertex[name]=visual[:,column]
        vertex["original_"+name]=original[:,column]
    vertex["alpha"]=255
    vertex["source_index"]=np.arange(len(points),dtype=np.uint32)
    raw=folder/"input.ply"
    PlyData([PlyElement.describe(vertex,"vertex")],text=False,byte_order="<",
            comments=["Original Color3DMatch XYZ and point order.",
                      "original_red/green/blue retain source RGB for all conditions."]).write(raw)
    array=folder/"input.npy"
    np.save(array,np.column_stack([points,visual,np.zeros((len(points),3)),np.arange(len(points))]))
    return {"raw_filepath":str(raw),"filepath":str(array)},visual

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene",default="7-scenes-redkitchen")
    parser.add_argument("--fragments",type=int,nargs="+",default=[0,1])
    parser.add_argument("--output",type=Path,default=PROJECT/"saved/color3dmatch_rgb_comparison")
    args=parser.parse_args()
    args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    gpu=os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu not in (api.GPU_0,api.GPU_1) or torch.cuda.device_count()!=1:
        raise RuntimeError("Select one healthy GPU by its UUID")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    checkpoint=PROJECT/"checkpoints/scannet200/scannet200_val.ckpt"
    checksum=digest(checkpoint)
    if checksum!=EXPECTED_SHA256: raise ValueError("Unexpected checkpoint digest")
    overrides=[
        "data/datasets=scannet200","data.num_labels=200","general.num_targets=201",
        "general.train_on_segments=false","general.eval_on_segments=false",
        "model.num_queries=150","general.topk_per_image=750",
        "general.use_dbscan=true","general.dbscan_eps=0.95",
        "general.train_mode=false","data.test_mode=test","+model._recursive_=false",
    ]
    with api.initialize_config_dir(config_dir=str(PROJECT/"conf")):
        config=api.compose(config_name="config_base_instance_segmentation",overrides=overrides)
    config.general.checkpoint=str(checkpoint)
    config.general.save_dir=str(args.output)
    config.general.experiment_name="color3dmatch_rgb_comparison"
    api.OmegaConf.save(config,args.output/"config.yaml",resolve=True)
    engine=api.InstanceSegmentation(config)
    state=torch.load(checkpoint,map_location="cpu")["state_dict"]
    core={key.removeprefix("model."):value for key,value in state.items() if key.startswith("model.")}
    print("RGB_COMPARISON_WEIGHTS",engine.model.load_state_dict(core,strict=True),len(core),flush=True)
    del state,core
    engine.to("cuda:0").eval()
    metadata=api.InferenceLabelMetadata()
    engine.validation_dataset=metadata
    engine.test_dataset=metadata
    collate=api.instantiate(config.data.test_collation)
    mean,std=inspect.signature(api.SemanticSegmentationDataset).parameters["color_mean_std"].default
    mean,std=np.asarray(mean),np.asarray(std)
    exports.EXPECTED_SHA256=checksum
    exports.SCORE_THRESHOLD=.30
    exports.MIN_POINTS=20
    run={"status":"running","checkpoint_sha256":checksum,"gpu_uuid":gpu,"conditions":["gray","rgb"],
         "only_input_difference":"RGB feature values",
         "geometry_reference":"saved/predator_mask3d","threshold":.30,"minimum_points":20,
         "instance_ground_truth_available":False,"summaries":[]}
    for seed,index in enumerate(args.fragments):
        alias=f"{args.scene}__cloud_bin_{index}"
        source=PROJECT/"data/raw/color3dmatch/data/test"/args.scene/f"cloud_bin_{index}.npy"
        payload=np.load(source,allow_pickle=False)
        if payload.ndim!=2 or payload.shape[1]!=6 or not np.isfinite(payload).all():
            raise ValueError("Expected finite N x 6 XYZRGB")
        points=payload[:,:3]
        source_rgb=payload[:,3:]
        if source_rgb.min()<0 or source_rgb.max()>1: raise ValueError("Expected RGB in [0,1]")
        original=api.load_fragment(PROJECT/"data/raw/3dmatch_predator/data/indoor/test"/args.scene/f"cloud_bin_{index}.pth")
        if not np.array_equal(points,original): raise ValueError("Color and PREDATOR XYZ or point order differ")
        reference_path=PROJECT/"saved/predator_mask3d"/alias/"instances.json"
        reference=json.loads(reference_path.read_text())
        transform=np.asarray(reference["predator_adapter"]["original_to_model_transform"])
        rotation=transform[:3,:3]
        center=points.mean(0)
        if not np.allclose(transform[:3,3],-rotation@center): raise ValueError("Geometry reference differs")
        model_points=((points-center)@rotation.T).astype(np.float32)
        geometry_reference=None
        for mode in ("gray","rgb"):
            settings={"source_sha256":digest(source),"checkpoint_sha256":checksum,"mode":mode,
                      "geometry_reference_sha256":digest(reference_path),"seed":seed,
                      "threshold":.30,"minimum_points":20}
            folder=args.output/mode/alias
            marker=folder/"instances.json"
            if marker.exists():
                old=json.loads(marker.read_text())
                if old.get("rgb_comparison",{}).get("settings")!=settings:
                    raise ValueError("Existing results have different settings")
                required=[folder/(alias+"_instances.ply"),folder/"preview.png",folder/"predictions.npz"]
                if all(path.exists() for path in required):
                    run["summaries"].append(old["summary"])
                    continue
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            unit_rgb=np.full(source_rgb.shape,128/255,dtype=np.float32) if mode=="gray" else source_rgb.astype(np.float32)
            record,visual=prepare(points,source_rgb,unit_rgb,mode,alias)
            normalized=((unit_rgb-mean)/std).astype(np.float32)
            features=np.column_stack([normalized,model_points])
            sample=(model_points,features,np.arange(len(points),dtype=np.int32)[:,None],
                    alias,visual,np.zeros((len(points),3),dtype=np.float32),points,0)
            batch,targets,names=collate([sample])
            geometry=hashlib.sha256(batch.coordinates.numpy().tobytes()+
                batch.features[:,-3:].numpy().tobytes()+batch.inverse_maps[0].numpy().tobytes()).hexdigest()
            if geometry_reference is None: geometry_reference=geometry
            elif geometry!=geometry_reference: raise ValueError("Geometry changed between conditions")
            print("RGB_COMPARISON_START",alias,mode,len(points),len(batch.coordinates),geometry,flush=True)
            started=time.monotonic()
            sparse=ME.SparseTensor(features=batch.features[:,:-3].to("cuda:0"),
                                   coordinates=batch.coordinates,device="cuda:0")
            raw_coordinates=batch.features[:,-3:]
            with torch.no_grad():
                output=engine(sparse,point2segment=None,raw_coordinates=raw_coordinates.to("cuda:0"),is_eval=True)
                torch.cuda.synchronize()
                engine.eval_instance_step(output,targets,batch.target_full,batch.inverse_maps,names,
                    batch.original_coordinates,batch.original_colors,batch.original_normals,
                    raw_coordinates,batch.idx)
            prediction=engine.preds.pop(alias)
            elapsed=time.monotonic()-started
            exports.OUTPUT=args.output/mode
            summary=exports.export_prediction(record,prediction,"Gray RGB" if mode=="gray" else "Real RGB",
                elapsed,input_label="Uniform gray input" if mode=="gray" else "Source RGB",
                preview_rotation=rotation)
            restored=PlyData.read(folder/(alias+"_instances.ply"))["vertex"].data
            restored_xyz=np.column_stack([restored[name] for name in ("x","y","z")])
            if not np.array_equal(restored_xyz,points): raise ValueError("Output XYZ changed")
            if not np.array_equal(restored["source_index"],np.arange(len(points))): raise ValueError("Output point order changed")
            result=json.loads(marker.read_text())
            result["rgb_comparison"]={"settings":settings,"input":str(source),
                "original_to_model_transform":transform.tolist(),"geometry_sha256":geometry,
                "feature_rgb_sha256":hashlib.sha256(normalized.tobytes()).hexdigest(),
                "rgb_unit_range":[float(unit_rgb.min()),float(unit_rgb.max())],
                "xyz_and_order_preserved":True,"same_xyz_as_predator":True}
            exports.save_json(marker,result)
            if mode=="rgb":
                originals=args.output/"inputs"
                originals.mkdir(exist_ok=True)
                original_vertices=PlyData.read(record["raw_filepath"])["vertex"].data
                PlyData([PlyElement.describe(original_vertices,"vertex")],text=False,byte_order="<").write(
                    originals/(alias+"_original_rgb.ply"))
            summary["condition"]=mode
            run["summaries"].append(summary)
            exports.save_json(args.output/"run.json",run)
            print("RGB_COMPARISON_COMPLETE",json.dumps(summary),flush=True)
            del sparse,output,prediction,batch,targets
            torch.cuda.empty_cache()
            gc.collect()
    run["status"]="complete"
    exports.save_json(args.output/"run.json",run)
    print("RGB_COMPARISON_ALL_COMPLETE",args.output,flush=True)

if __name__=="__main__":
    main()
