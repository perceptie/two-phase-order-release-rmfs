"""Rebuild the 12 publication figures without overwriting released artwork."""
from pathlib import Path
import os, subprocess, sys, tempfile
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.getenv("RMFS_FIG_OUT", ROOT/"outputs/figures")).resolve()
SRC=ROOT/"figures/src"

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,"-B",ROOT/"figures/scripts/plots.py"],check=True)
    with tempfile.TemporaryDirectory() as temp:
        profile=Path(temp).resolve()
        fonts=profile/"user/fonts"
        fonts.mkdir(parents=True)
        for path in Path("/System/Library/Fonts/Supplemental").glob("Times New Roman*.ttf"):
            (fonts/path.name).symlink_to(path)
        subprocess.run(["soffice","-env:UserInstallation="+profile.as_uri(),"--headless",
                        "--convert-to","pdf","--outdir",OUT,SRC/"fig02.pptx",SRC/"figS1.pptx"],check=True)
    for name in ["fig02","figS1"]:
        subprocess.run(["pdftoppm","-png","-r","300","-singlefile",OUT/(name+".pdf"),OUT/name],check=True)
        subprocess.run(["pdftoppm","-gray","-png","-r","300","-singlefile",OUT/(name+".pdf"),OUT/(name+"-grey")],check=True)
    for name in [f"fig{i:02d}" for i in range(1,8)]+[f"figS{i}" for i in range(1,6)]:
        if not (OUT/(name+".pdf")).read_bytes().startswith(b"%PDF"):
            raise RuntimeError(name)
    print("Built 7 main and 5 supplementary figures in",OUT)

if __name__=="__main__":
    main()
