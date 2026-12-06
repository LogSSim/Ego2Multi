"""Render the exported HEAD source frames with the exact extracted poses."""
import math
import subprocess

import cv2
import h5py
import numpy as np

from export_waypoint_review import EXAMPLES, OUT, case

WIDTH, HEIGHT = 1280, 446
FIELD_LEFT, FIELD_RIGHT = 568, 614
OPEN = (138,117,21)
CLOSED = (43,109,209)
INVALID = (128,130,121)
AXES = ((78,82,228),(108,159,42),(229,106,43))
PAPER = (248,249,250)
INK = (38,34,28)
SUB = (88,79,67)


def text(image, content, x, y, size=.51, color=INK, weight=1):
    cv2.putText(image,content,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,weight,cv2.LINE_AA)


def stroke(image, a, b, color, width=1):
    cv2.line(image,tuple(np.round(a).astype(int)),tuple(np.round(b).astype(int)),color,width,cv2.LINE_AA)


def axes(image, p, tips, *, light=False):
    for color, tip in zip(AXES,tips):
        if light:
            color=tuple(int(.55*c+.45*235) for c in color)
        a,b=[tuple(np.rint(point).astype(int)) for point in (p,tip)]
        cv2.arrowedLine(image,a,b,color,1 if light else 2,cv2.LINE_AA,tipLength=.22)


def world_grid(info, d):
    p=d['position']
    bowls=d['bowls']
    area=np.vstack([p[np.isfinite(p).all(1)],
                    bowls-[[66,66,0]],bowls+[[66,66,0]]])
    low,high=np.min(area,axis=0),np.max(area,axis=0)
    low[2]=min(low[2],0)
    high[2]+=32
    center=(low+high)/2
    yaw,pitch = -.64,.58
    matrix=np.array([[math.cos(yaw),-math.sin(yaw),0],
         [-math.sin(pitch)*math.sin(yaw),-math.sin(pitch)*math.cos(yaw),-math.cos(pitch)]])
    corners=np.array([[x,y,z] for x in [low[0],high[0]] for y in [low[1],high[1]] for z in [low[2],high[2]]])
    spread=np.abs((corners-center)@matrix.T).max(0)
    scale=np.min([.44*FIELD_LEFT/max(1,spread[0]),.37*362/max(1,spread[1])])
    def project(values):
        return (values-center)@matrix.T*scale+[FIELD_LEFT/2,229]
    canvas=np.full((HEIGHT,WIDTH,3),PAPER,'u1')
    text(canvas,'Table marker frame / mm',24,59,.52,SUB)
    for x in np.arange(math.ceil(low[0]/50.)*50,high[0],50):
        stroke(canvas,*project(np.array([[x,low[1],0],[x,high[1],0]])),(222,226,226))
    for y in np.arange(math.ceil(low[1]/50.)*50,high[1],50):
        stroke(canvas,*project(np.array([[low[0],y,0],[high[0],y,0]])),(222,226,226))
    anchor=np.array([low[0],low[1],0.])
    for k in range(3):
        tip=anchor.copy()
        tip[k]+=70
        a,b=project(np.stack([anchor,tip]))
        stroke(canvas,a,b,SUB)
        text(canvas,'XYZ'[k],int(b[0])+2,int(b[1])-4,.47,SUB)
    for name,r in zip(('Lower','Upper'),bowls):
        phi=np.linspace(0,2*np.pi,65)
        circle=np.stack([r[0]+60*np.cos(phi), r[1]+60*np.sin(phi), np.full(len(phi),r[2])],axis=1)
        edge=project(circle)
        for j in range(0,len(edge)-1,2):
            stroke(canvas,edge[j],edge[j+1],SUB)
        b=project(r)
        text(canvas,name,int(b[0])-15,int(b[1]),.47,SUB)
    for i,(content,col) in enumerate([('Open',OPEN),('Closed',CLOSED),('Action invalid',INVALID)]):
        x=26 + [0,100,210][i]
        stroke(canvas,(x,407),(x+24,407),col,2)
        text(canvas,content,x+31,413,.49,SUB)
    points=project(p)
    for i in range(1,len(p)):
        if np.isfinite(points[i-1:i+1]).all() and info["milliseconds"][i]-info["milliseconds"][i-1]<=120:
            stroke(canvas,points[i-1],points[i],(224,223,215))
    return canvas,project,points


def render():
    output=OUT/'robot_waypoints_head.mp4'
    args=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y','-f','rawvideo','-pix_fmt','bgr24',
          '-video_size',f'{WIDTH}x{HEIGHT}','-r','15','-i','-','-c:v','libx264','-threads','4',
          '-preset','fast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    count=0
    with subprocess.Popen(args,stdin=subprocess.PIPE) as process:
        try:
            for experiment in EXAMPLES:
                info,d=case(*experiment)
                background,project,points=world_grid(info,d)
                with h5py.File(d['source'],'r') as h5:
                    for i,raw in enumerate(h5['data/head_left_rgb']):
                        if i and np.isfinite(points[i-1:i+1]).all() and info["milliseconds"][i]-info["milliseconds"][i-1]<=120:
                            valid=d['valid'][i-1:i+1].all()
                            if valid or i%2:
                                stroke(background,points[i-1],points[i],
                                      (CLOSED if info['binary'][i] else OPEN) if valid else INVALID,
                                      2 if valid else 1)
                        frame=background.copy()
                        text(frame,info['id']+'   '+info['title'],25,31,.79,INK,2)
                        text(frame,'Recorded HEAD left',FIELD_RIGHT,31,.65,INK,2)
                        preview=cv2.resize(raw[:,:,::-1],(640,360),interpolation=cv2.INTER_AREA)
                        frame[54:414,FIELD_RIGHT:FIELD_RIGHT+640]=preview
                        xyz=d['position'][i]
                        if np.isfinite(xyz).all():
                            p=points[i]
                            cv2.circle(frame,tuple(np.rint(p).astype(int)),4,INK,-1,cv2.LINE_AA)
                            if d['valid'][i]:
                                if np.isfinite(d['angle'][i]) and d['angle'][i]>30:
                                    prior=d['position'][i-1]
                                    axes(frame,points[i-1],project(prior+38*d['rotation'][i-1].T),light=True)
                                axes(frame,p,project(xyz+38*d['rotation'][i].T))
                            projected=info['projection'][i]
                            if projected is not None:
                                glyph=np.asarray(projected).reshape(-1,2)*[640,360]+[FIELD_RIGHT,54]
                                if d['valid'][i]:
                                    axes(frame,glyph[0],glyph[1:])
                                cv2.circle(frame,tuple(np.rint(glyph[0]).astype(int)),4,(237,248,246),-1,cv2.LINE_AA)
                        opened='closed' if info['binary'][i] else 'open'
                        caption=f"Frame {i:03d}   {info['milliseconds'][i]/1000:.3f} s   {opened}"
                        angle=info['step_turn_deg'][i]
                        if d['valid'][i]:
                            if np.isfinite(angle):
                                caption+=f'   step {angle:.1f} deg'
                        else:
                            caption+='   action invalid'
                        text(frame,caption,FIELD_RIGHT,436,.51,INK)
                        process.stdin.write(memoryview(frame).cast('B'))
                        count+=1
        finally:
            process.stdin.close()
        if process.wait()!=0:
            raise RuntimeError('Error creating the waypoint video')
    print('Rendered',count,'matched source frames',output,flush=True)


if __name__=='__main__':
    render()

