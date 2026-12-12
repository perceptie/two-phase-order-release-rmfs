"""Keep the two centered stage-title text boxes within the slide after CVPR-Figure export."""
import sys, zipfile, re
from pathlib import Path
path=Path(sys.argv[1])
with zipfile.ZipFile(path) as z:
    contents={n:z.read(n) for n in z.namelist()}
key='ppt/slides/slide1.xml'
def fit(match):
    node=match.group()
    if b'StageTitle' in node:
        node=re.sub(rb'(<a:off x=")-?\d+',lambda m:m[1]+b'127000',node)
        node=re.sub(rb'(<a:ext cx=")\d+',lambda m:m[1]+b'5511800',node)
    return node
contents[key]=re.sub(rb'<p:sp>.*?</p:sp>',fit,contents[key],flags=re.S)
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
    for n,b in contents.items(): z.writestr(n,b)
