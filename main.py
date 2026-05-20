from tensorflow.keras.models import load_model
from openai import OpenAI
import cv2
import numpy as np
import pyttsx3

# GPT 연결
client = OpenAI(
    api_key=("API_Key_입력")
)

# 모델 불러오기
bread_model = load_model(
    r"모델_경로",
    compile=False
)
noodle_model = load_model(
    r"모델_경로",
    compile=False
)
snack_model = load_model(
    r"모델_경로",
    compile=False
)

# 클래스 이름
bread_labels = [
    "순우유 통통팥팥팡",
    "몽글스틱 카스테라",
    "잘 익은 쑥 이야기"
]
noodle_labels = [
    "불닭납작당면 까르보",
    "불닭납작당면 로제",
]
snack_labels = [
    "고래밥",
    "눈을 감자",
    "계란과자"
]

# GPT 함수
def ask_gpt(product):
    try:
        prompt = f"""
        넌 식품 영양 정보 안내 AI이다.
        다음 식품에 대해 존댓말로 자세히 설명해라.

        식품 이름:
        {product}

        다음 순서대로 설명해라.
        1번. 섭취 방법
        조리 방법 또는 먹는 방법을 구체적으로 순서를 지켜 설명해라.

        2번. 영양 정보
        칼로리, 탄수화물, 단백질, 지방, 포화지방, 콜레스테롤, 나트륨, 당류에 대해 자세히 설명해라.

        3번. 알레르기 및 질병 관련 주의사항
        알레르기 유발 가능 성분, 고혈압 환자 주의 여부, 당뇨 환자 주의 여부, 과다 섭취 시 주의사항을 설명해라.

        다음은 설명을 할 때의 주의사항이다.
        기호 문자나 마크다운 기호를 사용하지 않고 문장 형태로 설명해라.
        음성 안내처럼 읽기 쉽게 설명해라.
        """
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        return response.choices[0].message.content

    except Exception as e:
        print("GPT 오류 :", e)
        return f"{product}의 GPT 정보를 가져오지 못했습니다."

# 카메라 설정
capture = cv2.VideoCapture(0)
capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = capture.read()
    cv2.imshow("VideoFrame", frame)
    key = cv2.waitKey(33)

    # s 누르면 예측
    if key == ord('s'):

        # 이미지 전처리
        image = cv2.resize(frame, (224, 224))
        image = np.asarray(image, dtype=np.float32)
        image = image / 255.0
        image = np.expand_dims(image, axis=0)

        # 예측
        bread_prediction = bread_model.predict(image)
        noodle_prediction = noodle_model.predict(image)
        snack_prediction = snack_model.predict(image)

        # bread 최고 클래스
        bread_index = np.argmax(bread_prediction)
        bread_score = bread_prediction[0][bread_index]
        bread_name = bread_labels[bread_index]

        # noodle 최고 클래스
        noodle_index = np.argmax(noodle_prediction)
        noodle_score = noodle_prediction[0][noodle_index]
        noodle_name = noodle_labels[noodle_index]

        # snack 최고 클래스
        snack_index = np.argmax(snack_prediction)
        snack_score = snack_prediction[0][snack_index]
        snack_name = snack_labels[snack_index]

        # 전체 결과 정리
        results = [
            (bread_name, bread_score),
            (noodle_name, noodle_score),
            (snack_name, snack_score)
        ]

        # 가장 높은 확률 선택
        product, score = max(results, key=lambda x: x[1])
        print("예측 결과: ", product)
        print("확률: ", score)

        # threshold
        if score > 0.8:
            answer = ask_gpt(product)
            print(answer)
            engine = pyttsx3.init()
            engine.say(answer)
            engine.runAndWait()
            engine.stop()
        else:
            print("정확도가 낮습니다.")

    # a 누르면 종료
    elif key == ord('a'):
        break

capture.release()
cv2.destroyAllWindows()
