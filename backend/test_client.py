import socketio
import asyncio

sio = socketio.AsyncClient()

@sio.event
async def connect():
    print('Connection established')
    # Emit dummy frames
    await sio.emit('video_frames', {'frames': ['dummy_base64']})

@sio.event
async def gesture_recognized(data):
    print(f"Message received from server: {data}")
    await sio.disconnect()

@sio.event
async def disconnect():
    print('Disconnected from server')

async def main():
    await sio.connect('http://127.0.0.1:8000')
    await sio.wait()

if __name__ == '__main__':
    asyncio.run(main())
