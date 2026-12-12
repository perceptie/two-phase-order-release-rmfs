"""Paths and atomic artifacts in the isolated v3 tree."""
from pathlib import Path
import json
import tempfile
import os
ROOT=Path(__file__).resolve().parents[3]
BASE=Path("data")
OUT=ROOT/BASE/"locked"
ENGINE=Path("src/rmfs_release/libwarehouse_rmfs.so")
def store(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,mode="w",delete=False) as f:
        json.dump(obj,f,indent=1,sort_keys=True,allow_nan=False)
        f.write("\n")
    os.replace(f.name,path)
