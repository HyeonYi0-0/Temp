import h5py
import numpy as np
import matplotlib.pyplot as plt

def print_hdf5_structure(file_path):
    """
    HDF5 파일을 열어 내부의 그룹, 데이터셋, 속성 구조를 재귀적으로 출력합니다.
    """
    try:
        with h5py.File(file_path, 'r') as f:
            print(f"HDF5 파일 '{file_path}'의 구조:")
            
            def print_item(name, obj):
                if isinstance(obj, h5py.Group):
                    print(f"  그룹: {name}")
                elif isinstance(obj, h5py.Dataset):
                    print(f"  데이터셋: {name}")
                    print(f"    - 크기: {obj.shape}")
                    print(f"    - 타입: {obj.dtype}")
                    print(f"    - 속성:")
                    if obj.attrs:
                        for key, value in obj.attrs.items():
                            print(f"      - {key}: {value}")
                    else:
                        print("      (없음)")
                else:
                    print(f"  기타 객체: {name}")

            f.visititems(print_item)

    except FileNotFoundError:
        print(f"오류: 파일 '{file_path}'를 찾을 수 없습니다.")
    except Exception as e:
        print(f"오류가 발생했습니다: {e}")
        
def print_hdf5_tree(file_path):
    """
    HDF5 파일을 열어 내부 구조를 트리 형식으로 출력합니다.
    """
    try:
        with h5py.File(file_path, 'r') as f:
            print("root")
            
            def print_group(group, indent=''):
                for name, obj in group.items():
                    print(f"{indent}|-{name}", end="")
                    if isinstance(obj, h5py.Dataset):
                        print(f" {obj.shape}")
                    elif isinstance(obj, h5py.Group):
                        print() # 그룹명 출력 후 개행
                        print_group(obj, indent + '  ')
                    else:
                        print() # 기타 객체 출력 후 개행
            
            print_group(f)

    except FileNotFoundError:
        print(f"오류: 파일 '{file_path}'를 찾을 수 없습니다.")
    except Exception as e:
        print(f"오류가 발생했습니다: {e}")
        
#---
# HDF5 파일에서 에피소드 데이터 추출 및 분석
#---
def analyze_and_plot_qpos(file_path):
    """
    HDF5 파일을 열어 첫 번째 에피소드의 qpos 데이터를 분석하고 그래프로 시각화합니다.
    """
    try:
        with h5py.File(file_path, 'r') as f:
            # dones 데이터를 기반으로 첫 번째 에피소드의 끝점 찾기
            dones = f['dones'][:]
            first_done_idx = np.where(dones)[0][0]
            
            # 첫 번째 에피소드에 해당하는 qpos와 actions 데이터 슬라이싱
            qpos_data = f['observations/qpos'][:first_done_idx + 1]
            actions_data = f['actions'][:first_done_idx + 1]

            # t+1 시점의 기대 qpos 계산: qpos[t] + actions[t]
            qpos_expected = np.zeros_like(qpos_data)
            qpos_expected[0] = qpos_data[0] # 첫 번째 값은 비교 대상이 없으므로 그대로 사용
            # qpos_expected[1:] = qpos_data[0] + np.cumsum(actions_data[:-1], axis=0)
            qpos_expected[1:] = qpos_data[0] + actions_data[:-1]
            

            #---
            # 그래프 시각화
            #---
            fig, axes = plt.subplots(2, 7, figsize=(21, 8))
            fig.suptitle(
                'Episode 1: Actual vs. Calculated qpos',
                fontsize=16
            )

            for i in range(14):
                row = i // 7
                col = i % 7
                ax = axes[row, col]
                
                # 'left'와 'right' 7차원씩 나누기
                side = 'left' if i < 7 else 'right'
                
                # 실제 qpos와 계산된 qpos를 각각 plot
                ax.plot(qpos_data[:, i], label='Actual qpos', color='b')
                ax.plot(qpos_expected[:, i], label='Calculated qpos', color='r', linestyle='--')
                
                ax.set_title(f'{side.capitalize()} Qpos Dim {i % 7}')
                ax.set_xlabel('Time Step')
                ax.set_ylabel('Qpos Value')
                ax.grid(True)
                
                if i == 0:
                    ax.legend()

            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            plt.savefig('qpos_comparison.png')
            print("Graph 'qpos_comparison.png' has been successfully created.")

    except FileNotFoundError:
        print(f"오류: 파일을 찾을 수 없습니다.")
    except Exception as e:
        print(f"오류가 발생했습니다: {e}")

# 위에서 생성한 'my_data.h5' 파일의 구조를 확인합니다.
# print_hdf5_structure('data.hdf5')
# print_hdf5_tree('data.hdf5')
analyze_and_plot_qpos('data.hdf5')

# root
# |-actions (681, 14)
# |-dones (681,)
# |-masks (681,)
# |-observations
#   |-images
#     |-left_hand_eye_cam (681, 256, 256, 3)
#     |-right_hand_eye_cam (681, 256, 256, 3)
#     |-top_cam (681, 256, 256, 3)
#   |-qpos (681, 14)
#   |-qvel (681, 12)
#   |-tcp_pos (681, 14)
#   |-tcp_vel (681, 12)
# |-rewards (681,)