import React, { useState, useEffect, useRef } from 'react';
import { Video, VideoOff, Send, MessageSquare, Mic, MicOff } from 'lucide-react';
import { LocalMLClient } from './LocalMLClient';
import './App.css';

// MediaPipe libraries loaded globally via index.html scripts
const Holistic = window.Holistic;
const Camera = window.Camera;
const drawConnectors = window.drawConnectors;
const drawLandmarks = window.drawLandmarks;
const FACEMESH_TESSELATION = window.FACEMESH_TESSELATION;
const POSE_CONNECTIONS = window.POSE_CONNECTIONS;
const HAND_CONNECTIONS = window.HAND_CONNECTIONS;

function App() {
  const [messages, setMessages] = useState([
    { id: 1, text: "Holistic Full-Body ASL Engine Initialized.", isLocal: false },
  ]);
  const [inputText, setInputText] = useState('');
  const [subtitle, setSubtitle] = useState('Show an ASL Sign...');
  const [isModelLoaded, setIsModelLoaded] = useState(false);
  const [debugLog, setDebugLog] = useState(['[INIT] App started...']);
  
  const [isVideoOn, setIsVideoOn] = useState(true);
  const [isMicOn, setIsMicOn] = useState(false);
  const [currentSentence, setCurrentSentence] = useState('');
  const isVideoOnRef = useRef(true);

  useEffect(() => {
    isVideoOnRef.current = isVideoOn;
    if (cameraRef.current) {
        if (isVideoOn) {
            cameraRef.current.start();
        } else {
            cameraRef.current.stop();
            // Also explicitly stop the video tracks to kill the webcam light
            if (videoRef.current && videoRef.current.srcObject) {
                videoRef.current.srcObject.getTracks().forEach(track => track.stop());
                videoRef.current.srcObject = null;
            }
            // Clear the skeleton off the screen
            if (canvasRef.current) {
                const ctx = canvasRef.current.getContext('2d');
                ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
            }
        }
    }
  }, [isVideoOn]);
  
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const holisticRef = useRef(null);
  const cameraRef = useRef(null);
  const gestureEstimatorRef = useRef(null);
  
  const liveClientRef = useRef(null);
  const frameCountRef = useRef(0);
  const landmarkSequenceRef = useRef([]);
  const lastWordTimeRef = useRef(0);

  const sentenceCommitTimerRef = useRef(null);

  useEffect(() => {
    // Initialize Live Gemini Client
    const handleTranslation = (text, is_final) => {
        console.log("Received from Backend:", text, "is_final:", is_final);
        
        // Show the latest prediction/sentence as the subtitle
        setSubtitle(`ASL: ${text}`);
        setDebugLog(prev => [...prev.slice(-19), `[PRED] ${text}`]);
        
        if (is_final) {
            // Backend finished the sentence via LLM, commit immediately
            setMessages(m => {
                // Don't add duplicate of the last message
                if (m.length > 0 && m[m.length - 1].text === text) return m;
                return [...m, { id: Date.now(), text: text, isLocal: true }];
            });
            setTimeout(() => setSubtitle('Show an ASL Sign...'), 2000);
        }
    };

    const handleStatus = (status) => {
        setDebugStats(status);
        setDebugLog(prev => [...prev.slice(-19), `[DBG] ${status}`]);
    };

    liveClientRef.current = new LocalMLClient(handleTranslation, handleStatus);
    liveClientRef.current.connect().catch(err => console.error("Local ML Connect Error", err));

    const initializeHolistic = async () => {
      const holistic = new Holistic({locateFile: (file) => {
        return `https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629/${file}`;
      }});
      
      holistic.setOptions({
        modelComplexity: 1,
        smoothLandmarks: true,
        enableSegmentation: false,
        smoothSegmentation: false,
        refineFaceLandmarks: false,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
      });
      
      holistic.onResults(onResults);
      holisticRef.current = holistic;
      setIsModelLoaded(true);

      if (videoRef.current) {
        const camera = new Camera(videoRef.current, {
          onFrame: async () => {
            if (videoRef.current && holisticRef.current) {
              await holisticRef.current.send({image: videoRef.current});
            }
          },
          width: 640,
          height: 480
        });
        camera.start();
        cameraRef.current = camera;
      }
    };

    initializeHolistic();

    return () => {
      if (cameraRef.current) cameraRef.current.stop();
      if (holisticRef.current) holisticRef.current.close();
    };
  }, []);

  const [currentDebugShape, setCurrentDebugShape] = useState("Waiting for Camera...");
  const [debugStats, setDebugStats] = useState("");

  const analyzeMotion = (buffer) => {
    // We no longer analyze motion locally. 
    // The Python Backend handles all Deep Learning analysis.
    return null;
  };

  const processDetectedWord = (word) => {
    const now = Date.now();
    if (now - lastWordTimeRef.current < 2500) return; 
    lastWordTimeRef.current = now;
    
    setSubtitle(`ASL: ${word}`);
    setMessages(prev => [...prev, { id: Date.now(), text: word, isLocal: true }]);
    
    setTimeout(() => {
        setSubtitle('Show an ASL Sign...');
    }, 2000);
  };

  // Video capture removed: Local ML only needs mathematical coordinates

  const onResults = (results) => {
    if (!canvasRef.current || !videoRef.current) return;
    
    const canvasCtx = canvasRef.current.getContext('2d');
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);

    if (!isVideoOnRef.current) {
        canvasCtx.restore();
        setCurrentDebugShape("Video Paused");
        return;
    }
    
    // Draw debugging skeleton
    if (results.poseLandmarks) {
        drawConnectors(canvasCtx, results.poseLandmarks, POSE_CONNECTIONS, {color: '#00FF00', lineWidth: 2});
        drawLandmarks(canvasCtx, results.poseLandmarks, {color: '#FF0000', lineWidth: 1, radius: 2});
    }
    if (results.faceLandmarks) {
        drawConnectors(canvasCtx, results.faceLandmarks, FACEMESH_TESSELATION, {color: '#C0C0C070', lineWidth: 1});
    }
    if (results.rightHandLandmarks) {
        drawConnectors(canvasCtx, results.rightHandLandmarks, HAND_CONNECTIONS, {color: '#00CC00', lineWidth: 3});
        drawLandmarks(canvasCtx, results.rightHandLandmarks, {color: '#FF0000', lineWidth: 2, radius: 3});
    }
    if (results.leftHandLandmarks) {
        drawConnectors(canvasCtx, results.leftHandLandmarks, HAND_CONNECTIONS, {color: '#00CC00', lineWidth: 3});
        drawLandmarks(canvasCtx, results.leftHandLandmarks, {color: '#FF0000', lineWidth: 2, radius: 3});
    }
    
    canvasCtx.restore();

    if (!results.poseLandmarks && !results.rightHandLandmarks && !results.leftHandLandmarks && !results.faceLandmarks) {
        setCurrentDebugShape("No Person");
        return;
    }

    const formatLandmarks = (lms, length) => {
        if (!lms) return new Array(length).fill([null, null, null]);
        return lms.map(lm => [
            lm.x !== undefined ? lm.x : null,
            lm.y !== undefined ? lm.y : null,
            lm.z !== undefined ? lm.z : null
        ]);
    };
    
    const holisticFrame = [];
    
    // Face: 468 landmarks
    holisticFrame.push(...formatLandmarks(results.faceLandmarks, 468));
    
    // Left Hand: 21 landmarks
    holisticFrame.push(...formatLandmarks(results.leftHandLandmarks, 21));
    
    // Pose: 33 landmarks
    holisticFrame.push(...formatLandmarks(results.poseLandmarks, 33));
    
    // Right Hand: 21 landmarks
    holisticFrame.push(...formatLandmarks(results.rightHandLandmarks, 21));

    // Person is visible!
    setCurrentDebugShape("Signing...");
    
    // Save the full 543-landmark frame to our 30-frame sequence buffer
    landmarkSequenceRef.current.push(holisticFrame);
    if (landmarkSequenceRef.current.length > 30) {
        landmarkSequenceRef.current.shift();
    }

    // Send the sequence to the backend every 5 frames for extremely fast recognition.
    // This allows the temporal smoothing to converge 3x faster.
    frameCountRef.current += 1;
    if (landmarkSequenceRef.current.length === 30 && frameCountRef.current % 5 === 0) {
        if (liveClientRef.current) {
            liveClientRef.current.sendSequence(landmarkSequenceRef.current);
        }
    }
  };

  const handleSendMessage = (e) => {
    e.preventDefault();
    if (!inputText.trim()) return;
    setMessages(prev => [...prev, { id: Date.now(), text: inputText, isLocal: true }]);
    setInputText('');
  };

  return (
    <div className="app-container">
      <div className="video-section glass-panel">
        <div className="video-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', width: '100%', marginBottom: '15px' }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
              <h2 style={{display: 'flex', alignItems: 'center', gap: '8px', margin: 0}}><Video size={18} /> ASL Interpreter</h2>
              <div className="flex items-center gap-2" style={{display: 'flex', alignItems: 'center', gap: '8px'}}>
                <span className={`status-indicator ${isModelLoaded ? 'loaded' : 'loading'}`} style={{ backgroundColor: isModelLoaded ? '#10b981' : '#f59e0b' }}></span>
                <span style={{fontSize: '0.85rem', color: 'var(--text-secondary)'}}>
                  {isModelLoaded ? `Holistic Engine Active | ${currentDebugShape}` : 'Loading Holistic Model...'}
                </span>
              </div>
          </div>
          
          <div className="controls" style={{display: 'flex', gap: '10px'}}>
              <button 
                onClick={() => setIsVideoOn(!isVideoOn)}
                style={{ padding: '8px 16px', borderRadius: '8px', border: 'none', backgroundColor: isVideoOn ? '#10b981' : '#ef4444', color: 'white', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 'bold'}}
              >
                  {isVideoOn ? <Video size={16} /> : <VideoOff size={16} />}
                  {isVideoOn ? "Video On" : "Video Off"}
              </button>
              <button 
                onClick={() => setIsMicOn(!isMicOn)}
                style={{ padding: '8px 16px', borderRadius: '8px', border: 'none', backgroundColor: isMicOn ? '#10b981' : '#374151', color: 'white', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 'bold'}}
              >
                  {isMicOn ? <Mic size={16} /> : <MicOff size={16} />}
                  {isMicOn ? "Mic On" : "Mic Off"}
              </button>
          </div>
        </div>
        
        <div className="video-container" style={{ position: 'relative' }}>
          <video 
            ref={videoRef}
            autoPlay 
            playsInline 
            muted 
            className="video-feed"
            style={{transform: 'scaleX(-1)'}} 
          />
          <canvas
            ref={canvasRef}
            className="video-feed"
            width={640}
            height={480}
            style={{
                position: 'absolute',
                top: 0,
                left: 0,
                width: '100%',
                height: '100%',
                transform: 'scaleX(-1)', // Match video mirroring
                pointerEvents: 'none'
            }}
          />
          <div style={{
              position: 'absolute',
              top: '10px',
              left: '10px',
              backgroundColor: 'rgba(0,0,0,0.7)',
              color: '#10b981',
              padding: '8px',
              borderRadius: '6px',
              fontSize: '0.85rem',
              fontFamily: 'monospace',
              zIndex: 10
          }}>
              {debugStats || "Waiting for hand..."}
          </div>
          <div className="subtitle-container">
            <div className="subtitle-text">
              {subtitle}
            </div>
          </div>
          <div style={{
              position: 'absolute',
              bottom: '60px',
              left: '10px',
              right: '10px',
              backgroundColor: 'rgba(0,0,0,0.85)',
              color: '#00ff88',
              padding: '8px',
              borderRadius: '6px',
              fontSize: '0.7rem',
              fontFamily: 'monospace',
              maxHeight: '150px',
              overflowY: 'auto',
              zIndex: 20,
              whiteSpace: 'pre-wrap',
              lineHeight: '1.4'
          }}>
              <div style={{color: '#ff0', marginBottom: '4px', fontWeight: 'bold'}}>🔍 LIVE DEBUG LOG:</div>
              {debugLog.map((line, i) => <div key={i}>{line}</div>)}
          </div>
        </div>
      </div>

      <div className="chat-section glass-panel">
        <div className="chat-header">
          <h2><MessageSquare size={18} /> Conversation</h2>
        </div>
        
        <div className="chat-messages">
          {messages.map((msg) => (
            <div key={msg.id} className={`chat-bubble ${msg.isLocal ? 'local' : 'remote'}`}>
              {msg.text}
            </div>
          ))}
        </div>
        
        <form className="chat-input-container" onSubmit={handleSendMessage}>
          <input 
            type="text" 
            className="chat-input"
            placeholder="Type a message..."
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
          />
          <button type="submit" className="send-button">
            <Send size={18} />
          </button>
        </form>
      </div>
    </div>
  );
}

export default App;
