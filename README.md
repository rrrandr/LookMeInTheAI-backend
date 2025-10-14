# Lie Detection

This project implements a bot that joins meetings, captures audio and video streams, and processes them for speech recognition and lie detection using Unity as the front-end interface. The bot integrates with Recall.ai and streams data via WebSocket connections.

### Configuration

#### 1. Constant File
In the `constant.py` file, add the following configurations:
- `audio_websocket_url`: WebSocket URL for audio streaming.
- `video_websocket_url`: WebSocket URL for video streaming.
- `recall_ai_bot_endpoint`: The endpoint URL of your Recall.ai bot.
- `bot_name`: Name of your bot.

#### 2. .env File
In the `.env` file, add your Recall.ai bot authentication token:
```bash
RECALL_AUTH_TOKEN=your_recall_ai_bot_auth_token
```


## 🔽 Download Model Files

Before running the project, download the required model weight files and place them in the `models` directory.

### Steps
1. Open the Google Drive folder:  
   https://drive.google.com/drive/folders/13Uupg4DAOL1B5k2e0hO1LnAxisq6Nxwl?usp=sharing

2. Download the following files:
   - `_mini_XCEPTION.102-0.66.hdf5`
   - `coveredMouthDetectionModel.h5`
   - `haarcascade_frontalface_default.xml`
   - `res10_300x300_ssd_iter_140000.caffemodel`

3. Place all downloaded files inside the `models` directory of your project.


### Setup and Usage

#### 1. Creating and Running the Bot
To create a bot and join a meeting, run the following command:
```bash
python bot.py --url meeting url
```

#### 2. Video Streaming WebSocket Server
To start the video streaming WebSocket server:
```bash
python video_websocket_server.py
```
- Port **8081**: Connects to the Recall.ai bot for video streaming.
- Port **8888**: Connects to Unity for sending speech recognition status.

#### 3. Audio Streaming WebSocket Server
To start the audio streaming WebSocket server:
```bash
python audio_websocket.py
```
- Port **8082**: Connects to the Recall.ai bot for audio streaming.
- Port **8080**: Connects to Unity for sending speech recognition status.

### Process Flow
1. Start all servers:
   - `video_websocket_server.py`
   - `audio_websocket.py`
   - Ensure the Recall.ai bot is running and has joined the meeting.
2. The bot captures audio and video streams and returns them to the respective WebSocket servers.
3. Unity receives responses for speech recognition status and processes them for lie detection.

### Notes
- Ensure the Recall.ai bot has the correct authentication token and meeting URL for a successful connection.
- Unity should be running to capture and display the processed speech recognition data for lie detection.
