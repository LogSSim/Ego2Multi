"""Fit the calibrated scene's known lemon shape and target hoop to RGB masks."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from model import lemon_vertices, pose
from rgb_masks import largest_component, semantic_masks


angles = np.arange(16)*2*np.pi/16
DIRECTIONS = np.column_stack((np.cos(angles),np.sin(angles)))


class RGBPose:
    def __init__(self, matrices, intrinsics, scene, *, ring_consensus=False):
        self.transforms = np.asarray(matrices)
        self.world_to_camera = np.linalg.inv(matrices)
        self.k = np.asarray(intrinsics)
        self.inv_k = np.linalg.inv(intrinsics)
        shape = scene["lemon"]
        self.radii = np.array(shape["radii_m"])
        self.shape = lemon_vertices(11,24,shape["profile_power"])*self.radii
        self.hoop_z = scene["ring"]["tube_radius_m"]
        self.ring_consensus = ring_consensus

    def rays(self,pixels,camera):
        xyz = np.column_stack((pixels,np.ones(len(pixels))))@self.inv_k[camera].T
        return xyz@self.transforms[camera,:3,:3].T

    def backproject_plane(self,pixels,camera,z):
        rays = self.rays(pixels,camera)
        center = self.transforms[camera,:3,3]
        return center + ((z-center[2])/rays[:,2,None])*rays

    def silhouette(self,xyz,camera):
        t = self.world_to_camera[camera]
        p = (xyz@t[:3,:3].T+t[:3,3])@self.k[camera].T
        return p[:,:2]/np.maximum(p[:,2,None],.06)

    def measure(self, images):
        detected = []
        ring_pts = []
        for camera,img in enumerate(images):
            yellow,blue = semantic_masks(img)
            yy,xx=np.where(blue)
            if len(xx)>=30:
                v=np.column_stack((xx[::3],yy[::3]))
                ring_pts.append(self.backproject_plane(v,camera,self.hoop_z)[:,:2])
            mask=largest_component(yellow)
            yy,xx=np.where(mask)
            if len(xx)<22 or min(np.ptp(xx),np.ptp(yy))<3:
                continue
            hull=cv2.convexHull(np.column_stack((xx,yy)).astype("int32")).reshape(-1,2)
            pixels=np.array([np.mean(xx),np.mean(yy)])
            detected.append((camera,hull@DIRECTIONS.T,pixels,len(xx),hull))
        return ring_pts,detected

    def corroborated_ring(self, images):
        """Recover a visible hoop when unrelated blue pixels invalidate the pooled fit."""
        if len(images) != 2:
            return None
        centers = []
        for camera, image in enumerate(images):
            blue = semantic_masks(image)[1]
            _, labels, stats, _ = cv2.connectedComponentsWithStats(blue, connectivity=8)
            center = None
            for label in (np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1):
                if stats[label, cv2.CC_STAT_AREA] < 30:
                    break
                y, x = np.where(labels == label)
                xy = self.backproject_plane(np.column_stack((x, y)), camera, self.hoop_z)[:, :2]
                if not np.isfinite(xy).all() or np.ptp(xy, axis=0).max() < .13:
                    continue
                circle = np.column_stack((2*xy, np.ones(len(xy))))
                candidate = np.linalg.lstsq(circle, (xy*xy).sum(axis=1), rcond=None)[0][:2]
                offsets = xy - candidate
                radii = np.linalg.norm(offsets, axis=1)
                radius = np.median(radii)
                if not .095 < radius < .137 or np.quantile(np.abs(radii-radius), .8) > .012:
                    continue
                angles = np.arctan2(offsets[:, 1], offsets[:, 0])
                occupied = np.histogram(angles, bins=12, range=(-np.pi, np.pi))[0] > 0
                if occupied.sum() >= 8:
                    center = candidate
                    break
            if center is None:
                return None
            centers.append(center)
        if np.linalg.norm(centers[0]-centers[1]) <= .03:
            return np.mean(centers, axis=0)
        return None

    def fit(self,images,prior=None,supported=False):
        poses=np.tile(np.eye(4),(2,1,1))
        valid=np.zeros(2,bool)
        ring, measurements=self.measure(images)
        self.ring_method = "missing"
        if ring:
            xy=np.concatenate(ring)
            x,y=xy.T
            center=np.linalg.lstsq(np.column_stack((2*x,2*y,np.ones(len(x)))),x*x+y*y,rcond=None)[0][:2]
            radial=np.linalg.norm(xy-center,axis=1)
            if np.ptp(xy,axis=0).max()>.13 and .095<np.median(radial)<.137:
                poses[0]=pose([*center,0.])
                valid[0]=True
                self.ring_method = "pooled"
        if not valid[0] and self.ring_consensus:
            center = self.corroborated_ring(images)
            if center is not None:
                poses[0] = pose([*center,0.])
                valid[0] = True
                self.ring_method = "component_consensus"
        if not measurements:
            return poses,valid,prior
        camera0,_,pixel,_,hull=measurements[0]
        p=self.backproject_plane(pixel[None],camera0,self.radii[2])[0]
        if len(measurements)>1:
            rays=np.stack([self.rays(pixel[None],view)[0] for view,_,pixel,_,_ in measurements])
            rays /= np.linalg.norm(rays,axis=1,keepdims=True)
            cross=np.eye(3)-rays[:,:,None]*rays[:,None,:]
            origins=np.stack([self.transforms[v,:3,3] for v,_,_,_,_ in measurements])
            stereo=np.linalg.lstsq(cross.reshape(-1,3),(cross@origins[...,None]).reshape(-1),rcond=None)[0]
            if np.linalg.norm(stereo-p)<.20 and stereo[2]>self.radii[2]-.020:
                p=stereo
        if prior is None:
            flat=self.backproject_plane(hull,camera0,self.radii[2])[:,:2]
            axis=np.linalg.eigh(np.cov(flat.T))[1][:,-1]
            orientation=np.array([np.arctan2(axis[1],axis[0]),0.,0.])
        else:
            orientation=prior[3:]
            if len(measurements)==1 and not supported:
                p=self.backproject_plane(pixel[None],camera0,np.clip(prior[2],self.radii[2],.16))[0]
        low,high=np.r_[[-.68,-.27,self.radii[2]-.004],orientation[0]-2.,-.85,-.85],np.r_[
            [ .20, .78, .30],orientation[0]+2.,.85,.85]
        x0=np.clip(np.r_[p,orientation],low+1e-9,high-1e-9)
        expected=[(v,s.max(0),n) for v,s,_,n,_ in measurements]
        support_scale=.007 if supported else .075

        def residual(x):
            rot=Rotation.from_euler("ZYX",x[3:]).as_matrix()
            xyz=self.shape@rot.T+x[:3]
            values=[]
            for view,outline,n in expected:
                pred=self.silhouette(xyz,view)
                error=(pred@DIRECTIONS.T).max(axis=0)-outline
                # A visible contour can be missing part of the true outline.
                weight = min(1.,np.sqrt(n/100))
                values.append(weight*(np.minimum(error,0)+.70*np.maximum(error,0)))
            tilt_scale=.25 if supported else 1.
            return np.r_[np.concatenate(values), (x[:2]-x0[:2])/.07,
                (x[2]-(self.radii[2] if supported else x0[2]))/support_scale,
                (x[3]-x0[3])*.45, x[4:]/tilt_scale]

        fit=least_squares(residual,x0,bounds=(low,high),loss="soft_l1",max_nfev=14,
                          x_scale=[.05,.05,.04,1.,1.,1.]).x
        rot=Rotation.from_euler("ZYX",fit[3:]).as_matrix()
        xyz=self.shape@rot.T+fit[:3]
        plausible=False
        for view,outline,count in expected:
            projection=self.silhouette(xyz,view)
            hull=cv2.convexHull(projection.astype(np.float32))
            ratio=count/max(cv2.contourArea(hull),1.)
            error=np.abs((projection@DIRECTIONS.T).max(axis=0)-outline).mean()
            plausible |= .22<ratio<1.65 and error<3.5
        if plausible:
            poses[1,:3,:3],poses[1,:3,3]=rot,fit[:3]
            valid[1]=True
            prior=fit
        return poses,valid,prior
