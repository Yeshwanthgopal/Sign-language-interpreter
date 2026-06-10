import { io } from 'socket.io-client';

export class LocalMLClient {
    constructor(onMessageCallback, onStatusCallback) {
        this.url = 'http://127.0.0.1:8000';
        this.onMessage = onMessageCallback;
        this.onStatus = onStatusCallback;
        this.socket = null;
        this.isConnected = false;
        this.isProcessing = false;
    }

    async connect() {
        return new Promise((resolve, reject) => {
            this.onStatus("Connecting to Local Python ML...");
            this.socket = io(this.url, {
                reconnection: true,
                reconnectionAttempts: 5,
                reconnectionDelay: 1000
            });

            this.socket.on('connect', () => {
                this.isConnected = true;
                this.onStatus("Connected to Fast Local AI");
                resolve();
            });

            this.socket.on('connect_error', (error) => {
                console.error("Local Backend Connection Error:", error);
                this.onStatus("Failed to connect to Python Backend.");
                reject(error);
            });

            this.socket.on('disconnect', () => {
                this.isConnected = false;
                this.onStatus("Disconnected from Local AI");
            });

            this.socket.on('prediction', (data) => {
                this.isProcessing = false;
                if (data.text && data.text !== "None" && data.text !== "Kaggle Model Missing (Check Terminal)") {
                    this.onMessage(data.text, data.is_final);
                }
            });

            this.socket.on('debug', (data) => {
                if (data.info) {
                    this.onStatus(data.info);
                }
            });
        });
    }

    sendSequence(sequenceArray) {
        if (!this.isConnected) return;
        
        if (!sequenceArray || sequenceArray.length === 0) return;

        this.onStatus(`Sending ${sequenceArray.length} frames...`);
        // console.log(`Sending sequence of length ${sequenceArray.length} to backend`);
        
        // Send the raw sequence array to local Python backend via WebSockets
        this.socket.emit('video_sequence', sequenceArray);
    }

    disconnect() {
        if (this.socket) {
            this.socket.disconnect();
        }
        this.isConnected = false;
    }
}
