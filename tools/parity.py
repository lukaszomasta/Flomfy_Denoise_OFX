import sys,glob,subprocess,time,numpy as np,torch
import OpenImageIO as oiio
sys.path.insert(0,'/mnt/StorageMedia6/Flomfy_UI/Flomfy_Compositing_Pack')
from flomfy_comp import denoise as D
D._device=lambda: torch.device(sys.argv[1] if len(sys.argv)>1 else 'cpu')
crop=len(sys.argv)<3 or sys.argv[2]!='full'
rd=lambda f: oiio.ImageBuf(f).get_pixels(oiio.FLOAT)[...,:3].astype(np.float32)
fs=sorted(glob.glob('/mnt/StorageMedia6/Flomfy_UI/scratch/jos_denoise/jos/plate.*.exr'))
img=np.stack([rd(f) for f in fs])
if crop: img=np.ascontiguousarray(img[:,700:1468,1000:2344])
n,h,w,_=img.shape
with open('clip.raw','wb') as f: f.write(np.array([n,h,w],np.int32).tobytes()); f.write(img.tobytes())
for args in [(7,0.1,1.5,1.0,0.0,0,0,1,.1),(7,1.0,1.5,1.0,0.5,0,0,1,.1),(0,1.0,1.5,1.0,0.0,0,0,1,.1),(7,1.0,1.5,1.0,0.0,1,0,1,.1),(7,1.0,1.5,1.0,0.0,0,1,1,.1),(7,0.0,1.5,1.0,0.0,.5,.8,2.5,0),(0,1.0,1.5,1.0,0.0,1,.5,1,.1)]:
    fr,am,ch,tol,sh,de,sp,sz,ha=args
    t=time.time(); py=D.denoise_frames(torch.from_numpy(img),fr,am,ch,tol,sh,only=7,detail=de,sharpen=sp,sharpen_size=sz,halo=ha)[0].numpy(); tp=time.time()-t
    r=subprocess.run(['../build/fd_cli','clip.raw','out.raw','7',str(fr),str(am),str(ch),str(tol),str(sh),'0',str(de),str(sp),str(sz),str(ha)],capture_output=True,text=True)
    cc=np.fromfile('out.raw',np.float32).reshape(h,w,3)
    d=np.abs(cc-py); src=img[7]
    print(args,'py %.2fs'%tp, r.stderr.strip(), '| max diff %.2e  mean diff %.2e  | removed rms py %.2e cpp %.2e'%(d.max(),d.mean(),np.sqrt(((py-src)**2).mean()),np.sqrt(((cc-src)**2).mean())))
