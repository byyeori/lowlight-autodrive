import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/pemra/dark_depth_iat_copy3/install/webots_ros2_tesla'
