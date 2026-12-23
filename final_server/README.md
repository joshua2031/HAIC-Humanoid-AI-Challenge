# Team 16 최종 추론 서버

서버 위치는 `gpu-team16:~/final_server`다. Qwen 3.5 4B는 33616, CLIP ViT-B/32와 방 분류기 v1215d, Cartesian BC, 단발 슛 Entry는 33617에서 동작한다. 두 포트 모두 서버의 127.0.0.1에서만 열린다. 모델과 Ollama 실행 파일은 서버 안에 복사했고, Python은 팀의 기존 `~/lab7_20261210/.venv`를 사용한다.

## 평가 노트북

이 브랜치의 `src/custom`을 사용한다. 평가 노트북에 팀 SSH 별칭과 공식 Conda·ROS 2 환경이 준비되어 있으면 `src`에서 아래 명령만 실행한다.

```bash
python3 main.py --llm-web
```

웹에서 명령을 제출하면 `custom/competition_link.py`가 팀 터널을 열고 서버를 확인한다. 제공된 자동 시작 스크립트는 서버의 `~/final_server/start_server.sh`에 있어야 한다. SSH 접속 정보는 평가 노트북에 둔다.

## 팀 개발용 사전 검사

아래 명령은 저장소 루트에서 개별 서비스 또는 수동 터널 실행을 확인할 때 사용한다.

```bash
bash final_server/with_final_server.sh python -B final_server/check.py
bash final_server/with_final_server.sh
```

두 번째 명령은 터널을 열고 서버를 확인한 뒤 `src`에서 `python main.py --llm-web`을 실행한다. 프로그램 종료 시 해당 터널만 닫는다. 포트가 이미 사용 중이면 `HAIC_TEAM_LOCAL_LLM_PORT`와 `HAIC_TEAM_LOCAL_INFERENCE_PORT`에 빈 포트를 지정한다.

## 별도 서버 세팅을 사용하는 경우

서버에서 `bash ~/final_server/start_server.sh`로 서비스를 확인한다. 평가 노트북에서 아래 터널을 유지한다.

```bash
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:33616:127.0.0.1:33616 -L 127.0.0.1:33617:127.0.0.1:33617 gpu-team16
```

공식 실행 터미널에서 다음 환경을 적용한다. `HAIC_HEADS_URL`은 CLIP 요청 경로를 바꾸므로 비워 둔다.

```bash
unset HAIC_HEADS_URL HAIC_M4_PRACTICE_TWO HAIC_M6_MOTION HAIC_M6_KICK HAIC_M6_STRATEGY
export HAIC_PLANNER_BACKEND=local HAIC_OLLAMA_MODEL=qwen3.5:4b
export HAIC_OLLAMA_HOST=http://127.0.0.1:33616
export HAIC_VLM_BACKEND=team HAIC_TEAM_INFERENCE_URL=http://127.0.0.1:33617
export HAIC_M6_STRIKE=entry
cd src
python main.py --llm-web
```

## 동작 범위

- 팀 노트북의 보행 노드와 M3 점프 제어는 기존처럼 제출한 custom 안의 가중치로 실행한다.
- 대회 실행에서 팀 서버로 요청하는 모델은 Qwen 플래너와 M4 방 분류기뿐이다. 기존 서버에 있는 팔과 킥 API는 사용하지 않는다.
- M5의 Cartesian BC와 M6의 단발 슛은 채점 PC가 `custom`에 포함된 가중치로 계산한다.
- `check.py`는 서버의 플래너와 방 분류기를 확인하고, M5·M6는 실행 중인 컴퓨터에서 합성 입력으로 출력을 검사한다. 실제 작업 성공 여부는 시뮬레이터에서 별도로 확인한다.
