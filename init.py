from Robotic_Arm.rm_robot_interface import *

# instantiate the RoboticArm class
arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
# create a connection to the robot arm, print the connection id
handle = arm.rm_create_robot_arm("192.168.1.18", 8080)

init_joint_pos = [1.6610000133514404, 84.41400146484375, -77.4280014038086, -2.815999984741211, -70.68000030517578, 89.62699890136719]
right_write_params = rm_peripheral_read_write_params_t(1, 40000, 1)

print("move to init pos and open gripper")
print(arm.rm_movej(init_joint_pos, 20, 0, 0, 1))
print(arm.rm_write_single_register(right_write_params, 100))

arm.rm_delete_robot_arm()
