import asyncio
import websockets
import json
from ML_Modules.speech_detection import speech_recognition

unity_clients = set()

async def audio_streaming(websocket, rate=16000, chunk=512):
    try:
        async for message in websocket:
            if isinstance(message, str):
                print("Received string message, skipping.")
                continue
            
            participant_id = int.from_bytes(message[0:4], byteorder='little')
            audio_data = message[4:]  # Remaining data is the audio

            # Process the audio data for speech detection
            is_speaking = speech_recognition(audio_data, rate)
            print(f"Participant {participant_id} is speaking: {is_speaking}")

            if unity_clients:
                is_speaking = json.dumps(is_speaking)
                # Send to all Unity clients
                await asyncio.gather(*[client.send(is_speaking) for client in unity_clients])

    except Exception as e:
        print("Audio streaming error:", e)


# Unity WebSocket connection handler
async def handle_unity_connection(websocket, path):
    print("Unity client connected.")
    unity_clients.add(websocket)
    try:
        async for message in websocket:
            print("Received a message from Unity (optional handling).")
    except websockets.ConnectionClosed:
        print("Unity client disconnected.")
    finally:
        unity_clients.remove(websocket)


# Start WebSocket server for Unity and audio streaming
async def start_audio_server():
    print("Audio Server is starting...")
    unity_server = await websockets.serve(handle_unity_connection, "localhost", 8080)
    audio_server = await websockets.serve(audio_streaming, "localhost", 8082, max_size=None)
    print("Audio Server is listening on ws://localhost:8082 and Unity server on ws://localhost:8080")
    await asyncio.Future()  # Run forever


def main():
    asyncio.run(start_audio_server())


if __name__ == "__main__":
    main()
