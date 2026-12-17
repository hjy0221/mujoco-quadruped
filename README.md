# MuJoCo 사족보행 · 거친 지형에서 직진하기

[윤상현의 사족보행 교재](https://wikidocs.net/book/21135) 12장 모델에 PPO 65,536스텝을 추가 학습하고, 진행 방향과 옆으로 벗어난 거리에 따라 좌우 보폭을 조절합니다. 몸통 추적 카메라로 0.5배속 반복 재생합니다.

## 실행

Python 3.12와 uv를 사용합니다. 저장소 루트에서 실행하세요.

```bash
uv sync --locked --python 3.12 --extra rl
# macOS
.venv/bin/mjpython ch13-wider-world/follow_ppo.py
# Linux
.venv/bin/python ch13-wider-world/follow_ppo.py
```

macOS에서 libpython3.12.dylib 오류가 나면 `bash fix_mjpython.sh` 후 `uv sync --locked --extra rl`을 다시 실행하세요. 창을 닫으면 종료됩니다.

## 평가

같은 거친 지형에서 초기 자세와 다리 위상을 바꾼 16회 실험입니다. 시드는 801~816이고 각 회차는 최대 10초입니다.

| 모델 | 전진(m/s) | 최종 횡이탈(m) | 최종 방향 오차(°) | 몸통 기울기 RMS(°) | 낙상 |
|---|---:|---:|---:|---:|---:|
| 기존 | 0.362 | 1.441 | 28.93 | 4.05 | 0/16 |
| 추가 PPO + 보폭 보정 | 0.410 | 0.580 | 15.07 | 4.16 | 0/16 |
| 기존 + 보폭 보정 | 0.376 | 0.908 | 13.65 | 4.46 | 0/16 |

개선 모델은 기존 대비 몸통 흔들림이 소폭 커졌습니다. 보정에는 시뮬레이터의 절대 위치와 방향을 사용합니다. 다른 지형이나 실제 기기에서의 성능은 검증하지 않았습니다.

```bash
.venv/bin/python ch13-wider-world/evaluate.py
```

[원시 결과](ch13-wider-world/out/rough_v1/final.json)는 위 표 순서이며 마지막 열은 낙상 비율입니다. `rough_train.py`로 재학습한 뒤 `stable.py`로 보정 계수를 선택할 수 있습니다. 두 스크립트는 각각 배포된 p4.zip과 stable.json을 덮어쓰므로 별도 복제본에서 실행하세요. stable.json은 계수 선택용이며 최종 평가와 구분합니다.

## 출처

[원본 실습 코드와 모델](https://github.com/sxngt/mujoco-bio-inspired-robotics-kr/tree/524cf4ff5ab6c0a111a90c9f4d6c6fee1b8a1830)에서 필요한 파일을 발췌했습니다. 원저작권과 [MIT 라이선스](LICENSE)를 유지합니다.
