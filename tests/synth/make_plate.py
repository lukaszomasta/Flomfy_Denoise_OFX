# Makes the synthetic test plate in tests/data (no real footage): Nuke -i -t tests/synth/make_plate.py <out dir>
# A procedural texture panning slowly (motion for the frame matching), a soft blob moving the other way (motion
# the matching must reject), hard edges, a dark corner near 0 (shadow lift), Nuke's Grain2 film grain on top.
# Writes <out dir>/plate.####.exr, frames 1-15, 256 x 160, float; tests/synth/to_raw.py makes the .raw clips.
import os
import sys
import nuke

out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else 'synth')
os.makedirs(out, exist_ok=True)
nuke.root()['first_frame'].setValue(1)
nuke.root()['last_frame'].setValue(15)
big = nuke.addFormat('512 352 1 fd_synth_big')
nuke.root()['format'].setValue(big)

def node(cls, inputs=(), **knobs):
    n = getattr(nuke.nodes, cls)()
    for i, src in enumerate(inputs):
        n.setInput(i, src)
    for k, v in knobs.items():
        n[k].fromScript(v) if isinstance(v, str) and v.startswith('{') else n[k].setValue(v)
    return n

# background: fractal noise in colour, with a checker for hard edges
noise = node('Noise', size=24, octaves=6, gain=0.6, zoffset=0.0)
tint = node('Grade', [noise], white=[0.9, 0.55, 0.35, 1], add=[0.05, 0.12, 0.2, 0])
check = node('CheckerBoard2', boxsize=40, color0=[0.05, 0.05, 0.05, 1], color1=[0.6, 0.6, 0.6, 1],
             color2=[0.05, 0.05, 0.05, 1], color3=[0.6, 0.6, 0.6, 1], centerlinewidth=0)
bg = node('Merge2', [tint, check], operation='multiply', mix=0.5)
# darken one side towards 0 so there are near-black shadows
ramp = node('Ramp', p0=[110, 0], p1=[260, 0], color=[1, 1, 1, 1])
dark = node('Merge2', [bg, ramp], operation='multiply')
pan = node('Transform', [dark], center=[256, 176])
pan['translate'].setAnimated()
for f, x, y in ((1, 0, 0), (15, 21, 9.8)):   # 1.5 px, 0.7 px a frame
    pan['translate'].setValueAt(x, f, 0)
    pan['translate'].setValueAt(y, f, 1)
# a soft bright blob moving the other way
blob = node('Radial', area=[0, 0, 70, 70], softness=0.8, color=[0.7, 0.55, 0.35, 1])
move = node('Transform', [blob])
move['translate'].setAnimated()
for f, x, y in ((1, 330, 200), (15, 230, 150)):
    move['translate'].setValueAt(x, f, 0)
    move['translate'].setValueAt(y, f, 1)
comp = node('Merge2', [pan, move], operation='plus')
crop = node('Crop', [comp], box=[128, 96, 384, 256], reformat=True)
# film grain (Grain2 gizmo, Kodak 5279 values, intensity doubled so there is plenty to remove)
grain = nuke.createNode('Grain2', inpanel=False)
grain.setInput(0, crop)
for k, v in dict(red_size=2.7, green_size=2.6, blue_size=2.4, red_i=1.0, green_i=0.76, blue_i=0.65,
                 red_m=0.5, green_m=0.8, blue_m=2.2, black=0.004, seed=7).items():
    grain[k].setValue(v)
write = node('Write', [grain], file=os.path.join(out, 'plate.####.exr').replace('\\', '/'), file_type='exr',
             datatype='32 bit float', channels='rgb', compression='none')
write['colorspace'].setValue('raw') if 'colorspace' in write.knobs() else None
write['raw'].setValue(True) if 'raw' in write.knobs() else None
nuke.execute(write, 1, 15)
print('wrote', out)
