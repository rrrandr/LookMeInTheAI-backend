import requests
import os
import argparse
from constants.constant import Const
from dotenv import load_dotenv

load_dotenv()
recall_auth_token = os.getenv("RECALL_AUTH_TOKEN")
rtmp_url = os.getenv("RTMP_ENDPOINT")


def recall_bot(meeting_url):
    url = Const.END_POINT_URL
    payload = {
        "meeting_url": meeting_url,
        "bot_name": Const.BOT_NAME,
        "real_time_media": {
            
            "rtmp_destination_url": rtmp_url                     


        }

    }
    headers = {
        "accept": Const.APPLICATION_FORMAT,
        "content-type": Const.CONTENT_TYPE,
        "Authorization": recall_auth_token
    }

    response = requests.post(url, json=payload, headers=headers)

    print(response.text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Provide a meeting URL for the recall bot.")
    parser.add_argument('--url', type=str, required=True, help='Meeting URL')
    args = parser.parse_args()

    recall_bot(args.url)
