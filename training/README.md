# 팀 16 행동 정책 학습 자료

실행할 때는 [custom_16.zip](../custom_16.zip)의 `custom`만 조교 코드의 `src`에 둔다. 아래 자료는 학습 재현용이다. 실행 폴더와 분리하여 제출한다.

- [training_3_5.zip](training_3_5.zip)에는 점프 학습 코드와 자료, 합성 로봇팔 시연 60,000건과 학습 코드가 있다. 팀 서버에 보관한 파일과 해시가 같다. 재현은 별도 저장소 사본에서 진행한다. ZIP 안의 `training/mission_3/README.md`와 `training/mission_5/README.md`에 명령이 있다. 점프는 저장 계수를 다시 내보내 21개 배열을 비교했다. 로봇팔 데이터는 기록된 시드 20261118로 복원한 합성 시연이며 이 중 54,000건으로 다시 학습하고 6,000건으로 평가했다.
- [M6_entry_training.zip](M6_entry_training.zip)은 축구 정책의 학습·개발 자료다. `m06_goal/experiments/entry_1215/README.md`에 재현 절차가 있다. 제출본의 가중치 8개가 모두 일치하며 그중 `entry_*.npz` 6개를 수치 입력으로 다시 생성해 바이트 단위로 비교했다. 개발용 이전 주행 코드와 시험 기록도 들어 있으므로 채점용 코드와 섞지 않는다. 원본 고해상도 RGB-D 배열은 제외돼 있다.
- [m4_training_features.zip](../m4_training_features.zip)은 인식 모델용 별도 자료다. 정규화한 CLIP 특징으로 방 용도 판별기와 두 관측의 신뢰도를 검증하는 분류기를 재현한다. 원본 RGB 사진은 포함하지 않는다.

[학습 파일의 SHA-256과 대조 결과](../validation/training_check.json) · [방 인식 재현 결과](../validation/replay.log)

이 확인 범위에는 전체 물리 탐색의 재실행이나 원시 영상 제출이 필요한지에 대한 주최 측 판단이 포함되지 않는다. 제출 메일에는 팀명과 팀 번호 16을 함께 적는다.
