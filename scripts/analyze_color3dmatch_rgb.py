"""Validate and visualize the gray-versus-RGB Mask3D comparison."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from plyfile import PlyData
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import colorsys

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT/"saved/color3dmatch_rgb_comparison"

def palette(number):
    rgb=colorsys.hsv_to_rgb((number*.61803398875)%1,.75,.95)
    return np.rint(np.asarray(rgb)*255).astype(np.uint8)

def read_condition(alias,mode,points):
    folder=ROOT/mode/alias
    info=json.loads((folder/"instances.json").read_text())
    vertex=PlyData.read(folder/(alias+"_instances.ply"))["vertex"].data
    xyz=np.column_stack([vertex[name] for name in ("x","y","z")])
    assert np.array_equal(xyz,points)
    assert np.array_equal(vertex["source_index"],np.arange(len(points)))
    packed=np.load(folder/"predictions.npz")
    masks=np.unpackbits(packed["packed_masks"],axis=0,bitorder="little")[:len(points)].astype(bool)
    assert masks.shape==(len(points),750)
    assert np.isfinite(packed["scores"]).all()
    return {"info":info,"vertex":vertex,"ids":vertex["instance_id"],"labels":vertex["label_id"],
            "instances":info["instances"],"masks":masks}

def analyze(alias):
    source=PROJECT/"data/raw/color3dmatch/data/test/7-scenes-redkitchen"/(alias.split("__")[-1]+".npy")
    array=np.load(source,allow_pickle=False)
    points,rgb=array[:,:3],array[:,3:]
    gray=read_condition(alias,"gray",points)
    color=read_condition(alias,"rgb",points)
    for key in ("geometry_sha256",):
        assert gray["info"]["rgb_comparison"][key]==color["info"]["rgb_comparison"][key]
    assert gray["info"]["rgb_comparison"]["feature_rgb_sha256"]!=color["info"]["rgb_comparison"]["feature_rgb_sha256"]
    assert gray["info"]["checkpoint_sha256"]==color["info"]["checkpoint_sha256"]
    gid=[item["instance_id"] for item in gray["instances"]]
    cid=[item["instance_id"] for item in color["instances"]]
    overlaps=np.zeros((len(gid),len(cid)))
    for row,first in enumerate(gid):
        for column,second in enumerate(cid):
            a,b=gray["ids"]==first,color["ids"]==second
            overlaps[row,column]=np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))
    rows,columns=linear_sum_assignment(-overlaps)
    matched=[]
    color_map={}
    for row,column in zip(rows,columns):
        if overlaps[row,column]<.1: continue
        first,second=gray["instances"][row],color["instances"][column]
        matched.append({"gray_id":gid[row],"rgb_id":cid[column],"visible_mask_iou":float(overlaps[row,column]),
                        "gray_class":first["class"],"rgb_class":second["class"],
                        "gray_score":first["score"],"rgb_score":second["score"],
                        "gray_visible_points":first["visible_points"],"rgb_visible_points":second["visible_points"]})
        color_map[cid[column]]=gid[row]
    counter=len(gid)
    for number in cid:
        if number not in color_map: counter+=1;color_map[number]=counter
    report={"fragment":alias,"points":len(points),"same_xyz_and_point_order":True,
            "same_voxelized_geometry":True,"checkpoint_sha256":gray["info"]["checkpoint_sha256"],
            "unlabeled_to_labeled_points":int(np.count_nonzero((gray["ids"]==0)&(color["ids"]>0))),
            "labeled_to_unlabeled_points":int(np.count_nonzero((gray["ids"]>0)&(color["ids"]==0))),
            "semantic_label_changed_points":int(np.count_nonzero(gray["labels"]!=color["labels"])),
            "matched_visible_masks":matched,"display_rgb_palette":color_map}
    for mode,data in (("gray",gray),("rgb",color)):
        report[mode]={"displayed_instances":len(data["instances"]),
            "classes":dict(Counter(item["class"] for item in data["instances"])),
            "labeled_points":int(np.count_nonzero(data["ids"])),
            "labeled_fraction":float(np.mean(data["ids"]>0)),
            "instances":data["instances"]}
    transform=np.asarray(gray["info"]["rgb_comparison"]["original_to_model_transform"])
    return report,points@transform[:3,:3].T,rgb,gray,color,color_map

def render(report,coords,rgb,gray,color,color_map,point_size=2.):
    center=(coords.min(0)+coords.max(0))/2
    horizontal=coords[:,:2]-center[:2]
    eigenvalues,eigenvectors=np.linalg.eigh(horizontal.T@horizontal)
    direction=eigenvectors[:,eigenvalues.argmax()]
    azimuth=np.arctan2(direction[1],direction[0])-np.pi/4
    elevation=np.deg2rad(55)
    view=np.array([np.cos(elevation)*np.cos(azimuth),np.cos(elevation)*np.sin(azimuth),np.sin(elevation)])
    right=np.array([-np.sin(azimuth),np.cos(azimuth),0.])
    up=np.cross(view,right)
    projected=(coords-center)@np.stack([right,up,view]).T
    order=np.argsort(projected[:,2])
    gray_colors=np.full((len(coords),3),170,dtype=np.uint8)
    rgb_colors=gray_colors.copy()
    for number in np.unique(gray["ids"]):
        if number>0: gray_colors[gray["ids"]==number]=palette(int(number))
    for number,mapped in color_map.items(): rgb_colors[color["ids"]==number]=palette(mapped)
    panels=[("Original RGB",np.rint(rgb*255).astype(np.uint8),np.ones(len(coords),bool),None),
            (f'Gray RGB: {len(gray["instances"])} instances',gray_colors,gray["ids"]>0,gray),
            (f'Real RGB: {len(color["instances"])} instances',rgb_colors,color["ids"]>0,color)]
    fig,axes=plt.subplots(1,3,figsize=(15,5.4))
    for axis,(title,colors,foreground,data) in zip(axes,panels):
        rgba=np.column_stack([colors.astype(float)/255,np.where(foreground,1.,.20)])
        axis.scatter(projected[order,0],projected[order,1],c=rgba[order],s=point_size,linewidths=0,rasterized=True)
        axis.set_aspect("equal");axis.axis("off");axis.set_title(title,fontsize=12)
    fig.suptitle(report["fragment"]+" | same XYZ, checkpoint, geometry and seed",fontsize=13)
    fig.text(.5,.02,"Display colors are matched by mask overlap. Gray points are unassigned. No instance ground truth.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.94))
    fig.savefig(ROOT/(report["fragment"]+"_comparison.png"),dpi=150,facecolor="white")
    plt.close(fig)

def main():
    run=json.loads((ROOT/"run.json").read_text())
    assert run["status"]=="complete" and len(run["summaries"])==4
    reports=[]
    for alias in dict.fromkeys(item["scene"] for item in run["summaries"]):
        report,coords,rgb,gray,color,mapping=analyze(alias)
        render(report,coords,rgb,gray,color,mapping)
        reports.append(report)
        print("RGB_ANALYSIS",json.dumps({key:report[key] for key in ("fragment","points","unlabeled_to_labeled_points","labeled_to_unlabeled_points","semantic_label_changed_points")}),flush=True)
    output={"status":"complete","instance_ground_truth_available":False,
            "interpretation":"Prediction changes and confidence are not accuracy measurements.",
            "geometry_and_point_order_verified":True,"checkpoint_sha256":run["checkpoint_sha256"],
            "gpu_uuid":run["gpu_uuid"],"fragments":reports}
    (ROOT/"comparison.json").write_text(json.dumps(output,indent=2))
    lines=["# Fixed-gray versus real-RGB Mask3D comparison","",
           "Both conditions use the same XYZ, point order, upright transform, voxelization, checkpoint, seed and display thresholds.",
           "No instance ground truth is available. Instance counts, mask overlap and model confidence do not measure accuracy.","",
           "| Fragment | Gray instances | RGB instances | Gray labeled points | RGB labeled points |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for report in reports:
        a,b=report["gray"],report["rgb"]
        lines.append(f'| {report["fragment"]} | {a["displayed_instances"]} | {b["displayed_instances"]} | {a["labeled_points"]} | {b["labeled_points"]} |')
    for report in reports:
        lines.extend(["",f'## {report["fragment"]}',"",
            "| Gray ID/class/score | RGB ID/class/score | Visible-mask IoU |","| --- | --- | ---: |"])
        for match in report["matched_visible_masks"]:
            lines.append(f'| {match["gray_id"]} / {match["gray_class"]} / {match["gray_score"]:.3f} | {match["rgb_id"]} / {match["rgb_class"]} / {match["rgb_score"]:.3f} | {match["visible_mask_iou"]:.3f} |')
    (ROOT/"comparison.md").write_text("\n".join(lines)+"\n")
    print("RGB_ANALYSIS_READY",flush=True)

if __name__=="__main__":
    main()
