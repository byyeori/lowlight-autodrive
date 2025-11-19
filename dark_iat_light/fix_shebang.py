import os
import sys

# 이 스크립트는 현재 Conda 환경의 파이썬 경로를 가져옵니다.
# 예: /home/pemra/miniconda3/envs/IAT/bin/python
CORRECT_PYTHON_PATH = sys.executable
NEW_SHEBANG = f"#!{CORRECT_PYTHON_PATH}"

# 우리가 수정해야 할 ROS 2 실행 파일의 경로
ros_executable_path = os.path.expanduser(
    "~/dark_depth_iat/install/autonomous_controller/lib/autonomous_controller/autonomous_controller"
)

print(f"🎯 목표 파일: {ros_executable_path}")
print(f"🔧 수정할 파이썬 경로: {CORRECT_PYTHON_PATH}")

if not os.path.exists(ros_executable_path):
    print("❌ 에러: ROS 2 실행 파일을 찾을 수 없습니다. colcon build를 먼저 실행했는지 확인하세요.")
else:
    with open(ros_executable_path, "r+") as f:
        lines = f.readlines()
        
        if lines and lines[0].strip() != NEW_SHEBANG:
            print(f"기존 Shebang: {lines[0].strip()}")
            lines[0] = NEW_SHEBANG + "\n"
            f.seek(0)
            f.writelines(lines)
            f.truncate()
            print("✅ 성공: ROS 2 실행 파일의 파이썬 경로를 현재 Conda 환경으로 수정했습니다!")
        elif lines:
            print("👍 이미 올바른 파이썬 경로로 설정되어 있습니다.")
        else:
            print("🤷‍♂️ 파일이 비어있습니다.")
