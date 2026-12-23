# HAIC Humanoid AI Challenge · Team 16

이 저장소의 `src/custom`과 `custom_16.zip`에는 동일한 103개 파일이 들어 있습니다. 아래 검증 기록은 12월 18일 서버 배포 당시의 자료입니다. 이후 교체한 코드의 실행 결과는 별도로 검증하지 않았습니다. 팀 서버의 접속 설정과 배포 기록, 원시 실행 로그는 공개본에서 제외했습니다.

[제출 ZIP](custom_16.zip) · [경로 선택기](selector.html) · [수정 전 10개 배치 검증](validation/ten_maps_20261217/REPORT.md) · [행동 정책 학습 자료](training/README.md)

채점 PC에서 팀 SSH 별칭 `gpu-team16`과 공식 Conda·ROS 환경을 사용한다. `custom_16.zip`의 `custom` 폴더를 조교 코드의 `src` 아래에 둔다. 이 저장소에도 같은 파일이 `src/custom`에 배치돼 있다.

```bash
cd src
python3 main.py --llm-web
```

기본 배치에서는 [번호 없는 영어 프롬프트](prompt_default.txt)의 문단을 웹에 한 번 입력한다. 최종 배치가 공개되면 [선택기](selector.html)에서 목표 좌표, 고깔 색, 교실 위치를 고른 뒤 생성된 문단을 사용한다. 선택기는 교실 위치를 경로 계산에만 사용한다. 평가자가 허용한 두 방 추론이 기본값이다. 두 관측이 충분히 확실하면 세 번째 방을 추론하고, 판정이 겹치거나 불확실할 때만 추가로 확인한다.

웹에서 문단을 제출하면 팀 서버의 Qwen과 방 분류 모델에 자동으로 연결한다. [팀 설정](src/custom/TEAM_SETUP.md)에 모델 경로와 실행 절차가 있다.

현재 제출본은 평가용 토픽을 구독하지 않는다. 점프·킥 제어기가 종료 시 팀 내부 채널로 직접 정지와 제어 해제를 요청한다. 기본 배치에서 웹 지시 한 번으로 6개 미션 모두 통과했고 리스폰은 없었다. [보행 제어 수정 검증](validation/topic_fix_20261217/REPORT.md)

센서 누락 시 진행 중인 점프와 킥의 동작 계획을 최대 500ms까지 사용할 수 있다. [이전 버전의 누락 시험과 조건](validation/long_gap_20261217/REPORT.md) · [초기 시험 기록](validation/frame_drop_20261217/REPORT.md)

수정 전 10개 배치의 첫 실행은 8개가 6/6을 통과했다. 중간 VLM 연결 끊김 1건과 시작 전 SSH 연결 오류 1건을 기록했다. 같은 배치와 문장으로 재시험해 두 배치 모두 6/6으로 완주했다. [첫 시도와 재시험 결과](validation/ten_maps_20261217/results.csv)에 두 기록을 함께 보존했다.
