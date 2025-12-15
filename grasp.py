from dora import Node
import pyarrow as pa
from Robotic_Arm.rm_robot_interface import *
import numpy as np
import cv2
import time
from scipy.spatial.transform import Rotation as R

# rotation matrix and translation vector from camera to end effector, get from hand-eye calibration
rotation_matrix = np.array([[0.99626541, -0.00189474, -0.08632295], 
                            [0.00235725, 0.99998341, 0.00525635], 
                            [0.08631156, -0.0054402, 0.99625334]])
translation_vector = np.array([-0.18137702, -0.97354842, -1.51946556])

arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
handle = arm.rm_create_robot_arm("192.168.1.18", 8080)
right_write_params = rm_peripheral_read_write_params_t(1, 40000, 1)

init_joint_pos = [1.6579999923706055, 84.4020004272461, -77.4489974975586, -2.9660000801086426, -85.96299743652344, 89.55500030517578]
final_joint_pos = [36.599998474121094, 70.7490005493164, -83.0770034790039, -40.16999816894531, -81.1240005493164, 99.20700073242188]

def hat_from_rt(R, t):
    """
    compute homogeneous transformation matrix from rotation matrix and translation vector
    """
    hat = np.zeros((4, 4))
    hat[:3, :3] = R
    hat[:3, 3] = t.reshape(3)
    return hat

def decompose_T(T):
    return T[:3, :3], T[:3, 3]

def invert_T(T):
    """
    compute inverse of homogeneous transformation matrix
    """
    R, t = decompose_T(T)
    R_inv = R.T
    t_inv = -R_inv @ t
    return hat_from_rt(R_inv, t_inv)

def compute_tag_in_ee(R_EC, t_EC, pose_R, pose_t):
    T_E_C = hat_from_rt(R_EC, t_EC)

    T_C_tag = hat_from_rt(pose_R, pose_t)

    T_E_tag = T_E_C @ T_C_tag
    R_E_tag, t_E_tag = decompose_T(T_E_tag)
    return R_E_tag, t_E_tag


def main():
    node = Node()
    pa.array([])
    print(arm.rm_movej(init_joint_pos, 20, 0, 0, 1))
    print(arm.rm_write_single_register(right_write_params, 100))

    for event in node:
        if event["type"] == "INPUT" and event["id"] == "tag":
            value = event["value"].to_numpy(zero_copy_only=False)
            pose_R = value[0]["pose_R"]
            pose_t = value[0]["pose_t"]

            error_code, curr_state = arm.rm_get_current_arm_state()
            curr_joint = curr_state['joint']

            # compute homogeneous transformation matrix (tag in camera)
            T_cam_tag = np.eye(4)
            T_cam_tag[:3, :3] = np.array(pose_R).reshape(3, 3)
            T_cam_tag[:3, 3] = np.array(pose_t).reshape(3)

            # compute homogeneous transformation matrix (camera in work)
            T_cam_work = np.array([[ 0.99626541, -0.00189474, -0.08632295, -0.18137702], 
                                    [ 0.00235725, 0.99998341, 0.00525635, -0.97354842], 
                                    [ 0.08631156, -0.0054402, 0.99625334, -1.51946556], 
                                    [0, 0,0,1]])

            # compute homogeneous transformation matrix (tag in work)
            T_work_tag = np.linalg.inv(T_cam_work) @ T_cam_tag

            _, obj_pose_workframe = compute_tag_in_ee(rotation_matrix, translation_vector, np.array(pose_R).reshape(3,3), np.array(pose_t).reshape(3,1))

            algo_handle = Algo(rm_robot_arm_model_e.RM_MODEL_RM_65_E, rm_force_type_e.RM_MODEL_RM_B_E)
            target_pose_baseframe = algo_handle.rm_algo_cartesian_tool(curr_joint, obj_pose_workframe[0], obj_pose_workframe[1], obj_pose_workframe[2])

            # grasp vertically
            target_pose_baseframe[3:] = [-1.547, -0.006, -1.593]
            # fine tune the position
            target_pose_baseframe[2] += 0.06
            target_pose_baseframe[1] += 0.03
            # position above the object
            above_obj_pose_baseframe = target_pose_baseframe.copy()
            # fine tune the position
            above_obj_pose_baseframe[0] -= 0.2
            approach_pose_result = arm.rm_movej_p(above_obj_pose_baseframe, 20, 0, 0, 1)
            target_pose_baseframe[0] -= 0.09
            approach_pose_result = arm.rm_movej_p(target_pose_baseframe, 20, 0, 0, 1)
            # close the gripper
            print(arm.rm_write_single_register(right_write_params, 0))
            print(arm.rm_movej(init_joint_pos, 20, 0, 0, 1))
            print(arm.rm_movej(final_joint_pos, 20, 0, 0, 1))
            # open the gripper
            print(arm.rm_write_single_register(right_write_params, 100))
            print(arm.rm_movej(init_joint_pos, 20, 0, 0, 1))
            
if __name__ == "__main__":
    try:
        main()
    finally:
        arm.rm_delete_robot_arm()
