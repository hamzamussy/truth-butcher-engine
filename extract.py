# Split the Illustrator rig into one transparent PNG per part, keeping each part's position on the page.
import subprocess, json, os, copy, numpy as np, cv2
from lxml import etree
NS='{http://www.w3.org/2000/svg}'
S=6.0                      # render scale (page units -> px)
src=etree.parse('rig.svg'); R=src.getroot()
def g(id_): return R.find('.//*[@id="%s"]'%id_)
def kids(e): return [c for c in e if isinstance(c.tag,str)]
parts={}   # name -> element
parts['leg_R']=g('Right_x5F_Leg'); parts['leg_L']=g('Left_x5F_Leg')
parts['arm_R']=g('Right_x5F_Upper_x5F_Arm'); parts['arm_L']=g('Left_x5F_Upper_x5F_Arm')
for side,lib in (('R','Right_x5F_Hand_x5F_Library'),('L','Left_x5F_Hand_x5F_Library')):
    for h in kids(g(lib)):
        n=h.get('id').replace('_x5F_','_').rstrip('1')
        parts['hand_%s_%s'%(side,n)]=h
parts['torso']=g('Torso'); parts['tie']=g('_x2B_Red_x5F_Tie')
fb=kids(g('Face_x5F_Background'))
parts['face_back']=fb[0]; parts['face']=fb[1]; parts['hat']=g('Straw_x5F_Hat')
for m in kids(g('Mouths')):
    if m.get('id'): parts['mouth_'+m.get('id')]=m


parts['mustache']=g('_x2B_Mustache')
parts['eye_R_open']=g('Right_x5F_Pupil'); parts['eye_R_closed']=g('Right_x5F_Blink')
parts['eye_L_open']=g('Left_x5F_Pupil'); parts['eye_L_closed']=g('Left_x5F_Blink')
parts['brow_R']=g('Right_x5F_Eyebrow'); parts['brow_L']=g('Left_x5F_Eyebrow'); parts['rope']=g('_x2B_Rope')
# z order = document order
order=[e for e in R.iter() if e in parts.values()]
names={id(v):k for k,v in parts.items()}
zorder=[names[id(e)] for e in order]
W,H=595.28,841.89
meta={'scale':S,'page':[W,H],'z':zorder,'parts':{}}
for name,el in parts.items():
    t=copy.deepcopy(src); r=t.getroot()
    # map element in copy by path
    path=src.getpath(el); me=t.xpath(path)[0]
    for k2,e2 in parts.items():
        e3=t.xpath(src.getpath(e2))[0]
        if e3 is not me and me not in e3.iterancestors() : e3.set('style','display:none')
    me.set('style','display:inline')
    for a in me.iterancestors(): 
        if a.get('style')=='display:none': a.set('style','display:inline')
    t.write('/tmp/_p.svg')
    subprocess.run(['rsvg-convert','-z',str(S),'-f','png','-o','/tmp/_p.png','/tmp/_p.svg'],check=True)
    im=cv2.imread('/tmp/_p.png',cv2.IMREAD_UNCHANGED)
    a=im[...,3]; ys,xs=np.nonzero(a>0)
    if len(xs)==0: print('EMPTY',name); continue
    x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
    cv2.imwrite('parts/%s.png'%name,im[y0:y1,x0:x1])
    meta['parts'][name]={'x':int(x0),'y':int(y0),'w':int(x1-x0),'h':int(y1-y0)}
    print(name,x0/S,y0/S,(x1-x0)/S,(y1-y0)/S)
json.dump(meta,open('parts/meta.json','w'),indent=1)
