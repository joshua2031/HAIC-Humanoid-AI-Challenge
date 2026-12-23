# 미션 3 양발 점프 학습과 검증

실행 코드는 [src/custom/mission_3](../../src/custom/mission_3)에 있다. 기본 경로 `adaptive`는 첫 번째, 세 번째, 다섯 번째 틈을 점프로 넘고 두 번째와 네 번째 틈은 동쪽 연결로로 걷는다. 점프는 실행 PC에서 CPU로 계산한다. 학습용 파일을 채점 중 불러오지 않는다.

## 재현 방법

저장소 루트에서 실행한다. Python 3.10.20 및 [requirements.txt](requirements.txt)의 조합으로 검증했다. 기존 저장소의 G1 모델과 공통 보행 ONNX 파일이 필요하다. 오프라인 검증에는 ROS나 GPU 서버가 필요 없다.

```sh
python3.10 -m venv .venv-m3
. .venv-m3/bin/activate
python -m pip install -r training/mission_3/requirements.txt
python training/mission_3/train.py export --output /tmp/m3-export --check
python training/mission_3/train.py train --output /tmp/m3-train --workers 3 --check
python training/mission_3/validate.py --workers 3 --modes moderate heavy 0 10 14 18 22 28 --csv /tmp/m3-jumps.csv
```

- `export`는 저장한 계수로 `broad_jump.npz`를 조립한다. `train`은 초기 자세부터 다시 학습하고 중간 결과도 지정한 폴더에 기록한다. 각 명령은 별도 출력 폴더를 사용한다.
- `--check`는 결과의 모든 배열을 저장소 안의 점프 모델과 비교한다. 다른 CPU나 선형대수 라이브러리에서 전체 재학습 시 접촉 시점 등의 수치 차이가 누적될 수 있다.
- `validate.py`는 기본적으로 저장소의 점프 모델을 사용한다. 재학습한 모델은 `--policy /tmp/m3-train/broad_jump.npz`로 지정할 수 있다. `--count 10`을 붙이면 조건별로 처음 10개만 실행한다.

## 학습 데이터

| 파일 | 용도 |
| --- | --- |
| `data/initial.npz` | 기존 센서 로그에서 잘라 낸 출발 자세 6개 및 관측 시각, 추정 위치, 명령 도달 지연 |
| `data/walktrain.npz` | 평지 보행 후 정지한 자세 191개 |
| `data/approach.npz` | 접근 보행 후 정지한 자세 400개 |
| `data/hold.npz` | 별도 난수 시드로 생성한 검증용 자세 258개 |
| `data/fit.npz` | 학습 완료 후 저장한 궤적 계수, 도약 보정 행렬, 착지 추정 및 보정 계수 |

`obs` 한 행은 관절각 29개, 관절 속도 29개, 직전 관절 명령 29개, 각속도 3개와 IMU 추정 쿼터니언 4개로 구성된다. 아래 명령은 기록된 초기 자세를 유지하고 보행으로 만든 세 묶음을 별도 디렉터리에 재생성한다.

```sh
python training/mission_3/stances.py --output /tmp/m3-stances --workers 3
```

## 학습 과정

1. `base.py`와 `range_fit.py`에서 CMA-ES를 이용해 양발로 힘을 모으는 자세, 도약 거리와 발의 여유 높이를 최적화한다.
2. `trigger.py`에서 몸통 기울기와 각속도, 관절 상태를 이용해 도약 순간의 관절 명령을 보정하는 계수를 학습한다. 실행 시에는 팔꿈치가 명령을 따라오는 정도로 지연을 추정해 도약 시점을 조절한다.
3. `examples.py`에서 보행 자세 591개 중 설정한 각속도 및 관절 속도 범위에 드는 579개에 각기 두 가지 지연 조건을 적용한다. 도약 시작부터 360ms까지의 센서 기록 1,158개로 149개 입력에서 착지 관련 값 11개를 추정하는 릿지 회귀를 학습한다.
4. `landing.py`에서 추정값을 이용한 관절 보정을 반복 최적화한다. `bundle.py`가 계수와 관절 한계, 동작 궤적을 하나의 NumPy 파일로 내보낸다.

시뮬레이터의 실제 상태는 오프라인 물리 계산, 학습 목표 생성과 채점에만 사용한다. 실행 중에는 공개된 관절 센서와 IMU, 라이다, 센서 기반 위치 추정값과 시각만 사용한다. 코스 배치는 라이다에서 얻은 바닥 경계로 판단한다.

## 실행 중 사용하는 정보

- 룰북 13~14쪽에 공개된 폭 5개를 한 번씩 쓰는 120개 순열을 후보로 둔다. 첫 보행로와 마지막 보행로의 위치, 보행로 길이 1.15m는 기본 코드 [cliff_course.py](../../src/ros2_bridge/tools/cliff_course.py)에 정의된 고정 구조다. 실행 코드는 이 모듈이나 시나리오 파일을 불러오지 않는다.
- 첫 발판의 북쪽 끝은 y=20.75m이고 남쪽 끝은 y=19.60m이다. 첫 번째 준비 목표는 남쪽 끝에서 34cm 떨어진 (12.39, 19.94)m로 정했다. 다음 두 목표에도 같은 여유 거리를 둔다. 실제로 멈춘 위치는 매번 라이다로 추정한다.
- [course_scan.py](../../src/custom/mission_3/transfer/course_scan.py)에서 벽과 바닥을 관측한다. 바닥 점이 가설상의 틈 안에 들어가면 그 후보의 점수를 낮춘다. 유효한 스캔 세 장 이상에서 가능성이 높은 후보들이 세 도약 경계에 모두 동의해야 출발한다. 5개 폭의 순서 전체를 확정할 필요는 없다.
- [broad_jump.py](../../src/custom/mission_3/transfer/broad_jump.py)는 출발 좌표, 폭의 순서, 발 접촉 여부를 입력받지 않는다. 관절의 반응으로 추정한 지연에 맞춰 도약 시점을 조절한다. 예상과 달리 첫 명령 다음 주기에도 양쪽 엉덩관절이 펴지지 않고 몸통이 계속 앞으로 기울면 그 주기의 자세로 도약 명령을 한 번만 다시 계산한다. 이 보정은 회귀 모델 학습 이후에 추가했으며 전체 제어기의 검증에서는 기본으로 켜진다.
- [crossing.py](../../src/custom/mission_3/transfer/crossing.py)는 도약 전 쪼그리는 중에 센서가 끊기면 정지 보행으로 전환한다. 원래 발판과 안정된 기립을 확인했을 때만 한 번 다시 정렬한다. 실제 도약이나 리스폰 뒤에 같은 틈을 재시도하지 않는다. 착지 동작이 끝나고 다리를 편 채 정지한 경우에만 중력 방향으로 IMU의 누적 오차를 보정한다.
- 착지 직후 뒤로 기우는 경우에는 양쪽 다리의 관절각으로 추정한 발의 경사와 IMU 피치를 비교한다. 도약 후 39~91번째 제어 주기 사이에 발끝이 들리는 방향의 오차가 커지면 엉덩관절·무릎·발목과 허리의 목표를 함께 조정한다. 이는 착지 후 기립 동작에 더한 센서 피드백이다. 힘 센서나 시뮬레이터의 발 접촉 정보를 읽지 않는다.
- 도약 직전과 충격이 큰 구간에서는 65ms를 초과한 관절 관측 공백을 허용하지 않는다. 착지 오차를 이미 추정했고 IMU가 연속으로 들어왔을 때, 마지막 관측이 도약 후 18~24주기라면 최대 125ms, 40주기 이후에 몸통이 안정적이라면 최대 145ms까지 허용한다. 누락된 모터 명령은 보내지 않는다. 공중에서 제어를 중단한 경우 기립이 확인되거나 공식 리스폰이 반영될 시간을 둔 뒤 다음 미션으로 제어권을 넘긴다.

## 단일 점프 검증 범위

각 자세에서 틈의 순서와 출발 위치, 방향, 초기 IMU 오차를 바꾼다. `moderate`는 2~18ms 지연을 사용하며, `heavy`에서는 각 명령에 2.5% 확률로 6~30ms를 더하고 명령 순서를 유지한다. 숫자는 고정 지연 시간(ms)이다. 물리 계산은 2ms, IMU는 10ms, 관절 센서와 정책은 20ms 간격이다.

착지 후 일반 보행 제어로 복귀해 1.4초간 자세를 유지하고 다음 발판 범위 안에 있으면 성공으로 판정한다. 이 검사는 세 번의 연속 점프와 이동을 모두 수행하는 공식 미션 채점과 구분한다.

특정 시점에 관절 센서 콜백이 누락됐을 때도 시험할 수 있다. 아래 명령은 같은 초기 조건에서 정상 실행과 세 시점의 누락을 따로 비교한다. 프레임은 점프 준비 시작을 0으로 두고 20ms 간격으로 센다. 누락 중에는 기존 관절 명령을 유지하며 IMU와 물리 계산은 계속 진행한다. ROS 전체가 정지한 경우는 이 검사에 포함되지 않는다.

```sh
python training/mission_3/validate.py --modes moderate --count 40 --seed 874128 --miss-at 93 94 113 --miss-count 2 --csv /tmp/m3-missing.csv
```

추가로 아래 명령을 사용해 착지 피드백의 유무를 비교할 수 있다. `shock`은 준비 시작 후 92~134주기 사이에서 고른 명령 하나에 20~42ms의 지연을 더한다. 이 조건은 오프라인 물리 실험에만 적용하며 실제 미션 실행에는 들어가지 않는다. 착지 피드백의 계수 선택에 사용한 시드와 최종 확인용 시드는 각각 75315와 97133이다.

```sh
python training/mission_3/validate.py --seed 75315 --modes shock heavy moderate 22 28 --no-heel-feedback --csv /tmp/m3-before.csv
python training/mission_3/validate.py --seed 75315 --modes shock heavy moderate 22 28 --csv /tmp/m3-after.csv
```

`--relative-to-push`를 붙이면 실제 도약 명령을 보낸 시점부터 누락 주기를 센다. 아래는 착지 피드백을 추가하기 전 관절 신호 누락에 민감한 구간을 조사한 조건이다. 다섯 개의 콜백이 누락되면 양쪽 정상 관측 사이의 간격은 120ms다. 여섯 개가 누락되면 140ms다. 이 실험은 관측이 재개된 순간 제어를 이어갔을 때의 물리적 결과를 본다. ROS 어댑터의 중단 기준은 실행하지 않는다.

```sh
python training/mission_3/validate.py --modes moderate --seed 840116 --count 96 --no-heel-feedback --relative-to-push --miss-at 19 20 21 22 23 25 29 --miss-count 5 --csv /tmp/m3-120ms.csv
python training/mission_3/validate.py --modes moderate --seed 840116 --count 96 --no-heel-feedback --relative-to-push --miss-at 37 41 42 43 45 47 51 55 58 62 --miss-count 6 --csv /tmp/m3-140ms.csv
```
