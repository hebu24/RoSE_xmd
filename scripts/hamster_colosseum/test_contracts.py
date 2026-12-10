import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from geometry import unproject,reference_from_plan,map_window,pose_action,simulator_action,advance_cursor,policy_action


class Contracts(unittest.TestCase):
    def test_calibrated_projection_roundtrip(self):
        k=np.array([[400.,0,128],[0,420,128],[0,0,1]])
        ext=np.eye(4);ext[:3,:3]=Rotation.from_euler('xyz',[.3,-.2,.5]).as_matrix();ext[:3,3]=[.5,-.3,.7]
        cam=np.array([[.1,.03,1.2],[-.1,.02,.8]])
        pixels=cam@k.T;pixels=pixels[:,:2]/pixels[:,2:]
        pred=np.c_[pixels*1000/256,cam[:,2]]
        np.testing.assert_allclose(unproject(pred,k,ext,(256,256)),cam@ext[:3,:3].T+ext[:3,3],atol=1e-6)

    def test_unknown_orientation_and_gripper(self):
        plan=dict(waypoints=[[500,500,1],[600,500,1]],actions=[None,'Close Gripper'])
        v,m=reference_from_plan(plan,np.eye(3),np.eye(4),(2,2))
        self.assertFalse(m[:,3:6].any());self.assertEqual(m[0,6],0);self.assertEqual(m[1,6],1)
        w=map_window(v,m,0,np.zeros(7),np.ones(7))
        self.assertFalse(w[0,3:6].any());self.assertFalse(w[1,:7,2:].any())

    def test_invalid_plan_not_replaced_by_oracle(self):
        with self.assertRaises(ValueError):unproject([],np.eye(3),np.eye(4),(256,256))
        with self.assertRaises(ValueError):unproject([[0,0,-1]],np.eye(3),np.eye(4),(256,256))

    def test_action_roundtrip(self):
        pose=np.r_[[.2,-.1,.8],Rotation.from_euler('xyz',[.1,.4,2.]).as_quat()]
        restored=simulator_action(pose_action(pose,1))
        np.testing.assert_allclose(restored[:7],pose,atol=1e-6)

    def test_blank_reference_has_no_progress_leak(self):
        values=np.random.default_rng(0).normal(size=(4,7))
        window=map_window(values,np.zeros_like(values),2,np.zeros(7),np.ones(7))
        self.assertFalse(window.any())

    def test_rotation_branch_cut_adapter(self):
        poses=np.array([np.r_[[.2,0,1],Rotation.from_euler('xyz',[0,np.pi+d,0]).as_quat()] for d in [-.001,.001]])
        actions=np.stack([pose_action(x,0) for x in poses])
        self.assertGreater(np.linalg.norm(actions[0,3:6]-actions[1,3:6]),6.)
        stable=policy_action(actions)
        self.assertLess(np.linalg.norm(stable[0,3:6]-stable[1,3:6]),.01)
        for action,pose in zip(stable,poses):
            restored=simulator_action(action,relative_rotation=True)
            error=Rotation.from_quat(restored[3:7]).inv()*Rotation.from_quat(pose[3:7])
            self.assertLess(error.magnitude(),1e-6)

    def test_cursor_does_not_skip_pending_gripper_event(self):
        values=np.zeros((3,7));values[:,0]=[0,.1,.2]
        mask=np.zeros_like(values);mask[0,6]=1
        self.assertEqual(advance_cursor(np.zeros(3),values,0,mask,1),0)
        self.assertEqual(advance_cursor(np.zeros(3),values,0,mask,0),1)

    def test_temporal_unwrap_preserves_rotations(self):
        from rotation_continuity import unwrap_sequence,unwrap_near
        raw=Rotation.from_euler('z',np.linspace(0,2*np.pi+.1,100)[:,None]).as_rotvec()
        stable=unwrap_sequence(raw)
        self.assertLess(np.linalg.norm(np.diff(stable,axis=0),axis=1).max(),.1)
        self.assertLess((Rotation.from_rotvec(raw).inv()*Rotation.from_rotvec(stable)).magnitude().max(),1e-6)
        online=[raw[0]]
        for v in raw[1:]:online.append(unwrap_near(v,online[-1]))
        np.testing.assert_allclose(stable,np.asarray(online),atol=1e-7)


if __name__=='__main__':unittest.main()
