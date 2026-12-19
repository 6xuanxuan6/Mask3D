"""Verify and unpack ColorPCR's preprocessed Color3DMatch inside Mask3D."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import zipfile
import zlib

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT/"data/raw/color3dmatch"
EXPECTED_BYTES=1800106980
EXPECTED_SHA256="50b9b1b51cfd2711037a4534c6ef1b49f0ba74bef25cfec0ff3760ae742d9a7f"

def sha256(path):
    result=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b""): result.update(chunk)
    return result.hexdigest()

def main():
    archive=ROOT/"archives/my_data.zip"
    receipt=ROOT/"archives/archive_manifest.json"
    started=time.monotonic()
    while True:
        if archive.exists() and archive.stat().st_size==EXPECTED_BYTES and receipt.exists():
            try:
                transfer=json.loads(receipt.read_text())
                if transfer.get("complete") and transfer.get("sha256")==EXPECTED_SHA256: break
            except (ValueError,OSError): pass
        if time.monotonic()-started>7200: raise TimeoutError("Archive transfer did not finish")
        time.sleep(2)
    print("COLOR_SERVER_SHA256_START",flush=True)
    actual=sha256(archive)
    if actual!=EXPECTED_SHA256: raise ValueError("Transferred archive SHA256 differs")
    print("COLOR_SERVER_ARCHIVE_VERIFIED",actual,flush=True)
    catalog=json.loads((ROOT/"archives/archive_catalog.json").read_text())
    entries=[]
    splits={"train":{"fragments":0,"directories":set()},"test":{"fragments":0,"directories":set()}}
    with zipfile.ZipFile(archive) as zipped:
        actual_catalog={item.filename:(item.file_size,item.CRC) for item in zipped.infolist()}
        expected_catalog={item["name"]:(item["bytes"],item["crc32"]) for item in catalog["entries"]}
        if actual_catalog!=expected_catalog: raise ValueError("Archive directory mismatch")
        files=[item for item in zipped.infolist() if not item.is_dir()]
        for index,item in enumerate(files):
            if not item.filename.startswith("my_data/"): raise ValueError("Unexpected archive prefix")
            relative=Path(item.filename.removeprefix("my_data/"))
            target=(ROOT/relative).resolve()
            if not target.is_relative_to(ROOT.resolve()) or target.suffix.lower()==".sens":
                raise ValueError("Invalid archive target")
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if target.stat().st_size!=item.file_size or zlib.crc32(target.read_bytes())!=item.CRC:
                    raise ValueError("Existing dataset file differs: "+str(relative))
            else:
                with tempfile.NamedTemporaryFile(dir=target.parent,suffix=".extracting",delete=False) as output:
                    temporary=Path(output.name)
                    with zipped.open(item) as source:
                        while True:
                            chunk=source.read(1024*1024)
                            if not chunk: break
                            output.write(chunk)
                if temporary.stat().st_size!=item.file_size: raise ValueError("Incomplete extraction")
                os.replace(temporary,target)
            if relative.suffix==".npy":
                for split in splits:
                    if relative.parts[:2]==("data",split):
                        splits[split]["fragments"]+=1
                        splits[split]["directories"].add(relative.parent.name)
            entries.append({"path":relative.as_posix(),"bytes":item.file_size,"crc32":item.CRC})
            if (index+1)%500==0 or index+1==len(files):
                print("COLOR_EXTRACT_PROGRESS",index+1,len(files),flush=True)
    for split in splits: splits[split]["scene_directories"]=len(splits[split].pop("directories"))
    report={"complete":True,"source":"https://github.com/mujc2021/ColorPCR",
            "archive_bytes":EXPECTED_BYTES,"archive_sha256":actual,"files":len(entries),
            "expanded_bytes":sum(item["bytes"] for item in entries),"splits":splits,
            "point_cloud_fragments":sum(item["fragments"] for item in splits.values()),
            "sens_files":0,"entries":entries}
    temporary=ROOT/"dataset_manifest.json.partial"
    temporary.write_text(json.dumps(report,indent=2))
    os.replace(temporary,ROOT/"dataset_manifest.json")
    print("COLOR_DATASET_SERVER_READY",json.dumps({key:value for key,value in report.items() if key!="entries"}),flush=True)

if __name__=="__main__":
    main()
