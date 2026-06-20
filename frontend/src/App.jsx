import React, { useState, useEffect, useRef } from 'react';
import { Video, VideoOff, Send, MessageSquare, Mic, MicOff, PhoneOff, Hand, Sparkles, Palette, Trash2 } from 'lucide-react';
import { LocalMLClient } from './LocalMLClient';
import { ExpressionDetector } from './ExpressionDetector';
import { AREffects } from './AREffects';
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
  const [isTranslationActive, setIsTranslationActive] = useState(true);
  const [isChatCollapsed, setIsChatCollapsed] = useState(false);
  const [isARActive, setIsARActive] = useState(true);
  const [activeEffect, setActiveEffect] = useState(null);
  const [currentSentence, setCurrentSentence] = useState('');
  
  // Resizable Chat State
  const [chatWidth, setChatWidth] = useState(400);
  const isDraggingRef = useRef(false);
  const startXRef = useRef(0);
  const startWidthRef = useRef(0);
  
  const isVideoOnRef = useRef(true);
  const isTranslationActiveRef = useRef(true);
  const isARActiveRef = useRef(true);
  const [isAirPaintActive, setIsAirPaintActive] = useState(false);
  const isAirPaintActiveRef = useRef(false);
  const [paintColor, setPaintColor] = useState('#0a84ff');
  const paintColorRef = useRef('#0a84ff');
  const [showAirPaintWarning, setShowAirPaintWarning] = useState(false);
  
  // Air Paint Refs
  const airPaintHistoryRef = useRef([]); // Stores { type: 'marker'|'eraser', path: [{x,y}], color: string }
  const currentRightPathRef = useRef([]);
  const currentLeftPathRef = useRef([]);
  const lastDrawTimeRef = useRef(0);
  const airPaintParticlesRef = useRef([]); // Stores { x, y, vx, vy, alpha, color }

  useEffect(() => {
    paintColorRef.current = paintColor;
  }, [paintColor]);

  useEffect(() => {
    isVideoOnRef.current = isVideoOn;
    isTranslationActiveRef.current = isTranslationActive;
    isARActiveRef.current = isARActive;
    isAirPaintActiveRef.current = isAirPaintActive;
  }, [isVideoOn, isTranslationActive, isARActive, isAirPaintActive]);

  useEffect(() => {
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

  // Expression Debouncing
  const currentExpressionRef = useRef(null);
  const expressionFramesRef = useRef(0);
  const effectTimeoutRef = useRef(null);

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
        // Disabled `setDebugStats` and `setDebugLog` here.
        // The backend emits 'debug' strings containing fluctuating movement math 20 times a second.
        // Feeding these into a React state setter forces the entire heavy glassmorphism UI 
        // to fully re-render 20 times a second, which is the primary cause of all ASL lag.
        // console.log("[DBG]", status); 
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
      
      holistic.onResults((results) => {
        if (onResultsRef.current) onResultsRef.current(results);
      });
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

  const onResultsRef = useRef(null);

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
    
    // Draw debugging skeleton - REMOVED for clean UI
    
    canvasCtx.restore();

    if (isAirPaintActiveRef.current) {
        const now = Date.now();
        let isDrawing = false;

        // Marker (Physical Right Hand via webcam mirror logic)
        const rightHand = results.rightHandLandmarks;
        if (rightHand) {
            const indexTip = rightHand[8];
            const thumbTip = rightHand[4]; // Changed to Thumb for Pinch
            const fingerDist = Math.sqrt(Math.pow(indexTip.x - thumbTip.x, 2) + Math.pow(indexTip.y - thumbTip.y, 2));
            
            // Draw only if Pinching (Thumb and Index close together)
            if (fingerDist < 0.08) {
                isDrawing = true;
                lastDrawTimeRef.current = now;
                // Draw line midway between thumb and index for a natural feel
                const midX = (indexTip.x + thumbTip.x) / 2;
                const midY = (indexTip.y + thumbTip.y) / 2;
                currentRightPathRef.current.push({ x: midX, y: midY });
            } else if (currentRightPathRef.current.length > 0) {
                airPaintHistoryRef.current.push({ type: 'marker', path: [...currentRightPathRef.current], color: paintColorRef.current });
                currentRightPathRef.current = [];
            }
        } else if (currentRightPathRef.current.length > 0) {
            airPaintHistoryRef.current.push({ type: 'marker', path: [...currentRightPathRef.current], color: paintColorRef.current });
            currentRightPathRef.current = [];
        }

        // Eraser (Physical Left Hand via webcam mirror logic)
        const leftHand = results.leftHandLandmarks;
        if (leftHand) {
            const indexTip = leftHand[8];
            const thumbTip = leftHand[4]; // Changed to Thumb for Pinch
            const fingerDist = Math.sqrt(Math.pow(indexTip.x - thumbTip.x, 2) + Math.pow(indexTip.y - thumbTip.y, 2));
            
            // Erase only if Pinching (Thumb and Index close together)
            if (fingerDist < 0.08) {
                isDrawing = true;
                lastDrawTimeRef.current = now;
                const midX = (indexTip.x + thumbTip.x) / 2;
                const midY = (indexTip.y + thumbTip.y) / 2;
                currentLeftPathRef.current.push({ x: midX, y: midY });
            } else if (currentLeftPathRef.current.length > 0) {
                airPaintHistoryRef.current.push({ type: 'eraser', path: [...currentLeftPathRef.current] });
                currentLeftPathRef.current = [];
            }
        } else if (currentLeftPathRef.current.length > 0) {
            airPaintHistoryRef.current.push({ type: 'eraser', path: [...currentLeftPathRef.current] });
            currentLeftPathRef.current = [];
        }

        // Particle Blow Away Physics (2 seconds of inactivity)
        if (!isDrawing && airPaintHistoryRef.current.length > 0 && (now - lastDrawTimeRef.current > 2000)) {
            airPaintHistoryRef.current.forEach(stroke => {
                if (stroke.type === 'marker') {
                    stroke.path.forEach((pt, idx) => {
                        if (idx % 1 === 0) { // Use all points for denser ash
                            airPaintParticlesRef.current.push({
                                x: pt.x + (Math.random() - 0.5) * 0.01, // slight initial scatter
                                y: pt.y + (Math.random() - 0.5) * 0.01,
                                vx: (Math.random() - 0.5) * 0.01,
                                vy: (Math.random() * -0.015) - 0.005, // Slow drift upwards
                                alpha: Math.random() * 0.5 + 0.5, // Start more opaque
                                color: stroke.color,
                                size: Math.random() * 2.0 + 1.0 // Slightly larger ash size (1.0 - 3.0)
                            });
                        }
                    });
                }
            });
            airPaintHistoryRef.current = []; // Clear canvas instantly
        }
        
        canvasCtx.save();
        
        // Render Particles (Ash)
        if (airPaintParticlesRef.current.length > 0) {
            canvasCtx.globalCompositeOperation = 'source-over';
            airPaintParticlesRef.current.forEach(p => {
                canvasCtx.beginPath();
                canvasCtx.arc(p.x * canvasRef.current.width, p.y * canvasRef.current.height, p.size, 0, 2*Math.PI);
                canvasCtx.fillStyle = p.color;
                canvasCtx.globalAlpha = p.alpha;
                canvasCtx.shadowColor = p.color;
                canvasCtx.shadowBlur = 6; // Noticeable glow
                canvasCtx.fill();
                
                // Ash Physics update with wind turbulence
                p.x += p.vx;
                p.y += p.vy;
                p.vx += (Math.random() - 0.5) * 0.002; // Wavy horizontal wind
                p.alpha -= 0.008; // Slower, natural fade out
            });
            airPaintParticlesRef.current = airPaintParticlesRef.current.filter(p => p.alpha > 0);
        }
        
        // Render Chronological History
        const renderPath = (strokeObj) => {
            if (strokeObj.path.length < 2) return;
            
            canvasCtx.beginPath();
            canvasCtx.moveTo(strokeObj.path[0].x * canvasRef.current.width, strokeObj.path[0].y * canvasRef.current.height);
            for(let i=1; i<strokeObj.path.length; i++) {
                canvasCtx.lineTo(strokeObj.path[i].x * canvasRef.current.width, strokeObj.path[i].y * canvasRef.current.height);
            }
            
            canvasCtx.lineCap = 'round';
            canvasCtx.lineJoin = 'round';
            canvasCtx.globalAlpha = 1.0;

            if (strokeObj.type === 'eraser') {
                canvasCtx.globalCompositeOperation = 'destination-out';
                canvasCtx.strokeStyle = 'rgba(0,0,0,1)';
                canvasCtx.lineWidth = 50; // Thicker eraser
                canvasCtx.shadowBlur = 0;
                canvasCtx.stroke();
            } else {
                canvasCtx.globalCompositeOperation = 'source-over';
                
                // Magical Glow Layer
                canvasCtx.strokeStyle = strokeObj.color;
                canvasCtx.lineWidth = 12;
                canvasCtx.shadowColor = strokeObj.color;
                canvasCtx.shadowBlur = 20;
                canvasCtx.stroke();
                
                // White Core Layer
                canvasCtx.strokeStyle = '#ffffff';
                canvasCtx.lineWidth = 4;
                canvasCtx.shadowBlur = 0;
                canvasCtx.stroke();
            }
        };
        
        airPaintHistoryRef.current.forEach(stroke => renderPath(stroke));
        if (currentRightPathRef.current.length > 1) renderPath({ type: 'marker', path: currentRightPathRef.current, color: paintColorRef.current });
        if (currentLeftPathRef.current.length > 1) renderPath({ type: 'eraser', path: currentLeftPathRef.current });
        
        canvasCtx.restore();
        
        // ASL functionality bypassed
        setCurrentDebugShape("Air Paint Mode");
        return; 
    }

    if (!results.poseLandmarks && !results.rightHandLandmarks && !results.leftHandLandmarks && !results.faceLandmarks) {
        setCurrentDebugShape("No Person");
        return;
    }

    // Process Facial Expressions
    if (isARActiveRef.current && results.faceLandmarks) {
        const expressionObj = ExpressionDetector.detectExpression(results.faceLandmarks);
        
        // Debug stats removed to prevent React from re-rendering the entire app 30 times a second,
        // which was causing massive main-thread lag and breaking the ASL camera framerate.

        if (expressionObj && expressionObj.type) {
            // If the expression matches the currently debouncing one, increment counter
            if (currentExpressionRef.current === expressionObj.type) {
                expressionFramesRef.current += 1;
            } else {
                // Changed expression, reset counter
                currentExpressionRef.current = expressionObj.type;
                expressionFramesRef.current = 1;
            }

            // Only trigger if the expression has been held for 5 consecutive frames (~150ms)
            // This completely eliminates single-frame tracking noise and random jitter.
            if (expressionFramesRef.current >= 5) {
                setActiveEffect(expressionObj);
                
                // Reset the decay timer (500ms for fast responsiveness)
                if (effectTimeoutRef.current) clearTimeout(effectTimeoutRef.current);
                effectTimeoutRef.current = setTimeout(() => {
                    setActiveEffect(prev => prev ? { ...prev, type: null } : null);
                }, 500);
            }
        } else {
            // User is resting their face OR turned their head (expressionObj === null). 
            // Reset debounce counter.
            currentExpressionRef.current = null;
            expressionFramesRef.current = 0;

            // If an effect is still active (in its decay window), 
            // keep updating its coordinates so it tracks their resting face perfectly!
            // If expressionObj is null (head turned), we just let the decay timer kill it.
            if (expressionObj) {
                setActiveEffect(prev => {
                    if (prev && prev.type) {
                        return { ...expressionObj, type: prev.type };
                    }
                    return null;
                });
            }
        }
    } else if (!isARActiveRef.current) {
        currentExpressionRef.current = null;
        expressionFramesRef.current = 0;
    }

    const formatLandmarks = (lms, length) => {
        if (!lms) return new Array(length).fill([null, null, null]);
        return lms.map(lm => [
            lm.x !== undefined ? Math.round(lm.x * 1000) / 1000 : null,
            lm.y !== undefined ? Math.round(lm.y * 1000) / 1000 : null,
            lm.z !== undefined ? Math.round(lm.z * 1000) / 1000 : null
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

    // Send the sequence to the backend every frame for zero-lag recognition.
    // The LocalMLClient's 'isProcessing' lock will naturally throttle this to the backend's max capacity.
    frameCountRef.current += 1;
    if (landmarkSequenceRef.current.length === 30 && frameCountRef.current % 1 === 0) {
        // We removed the 'hasHands' performance gate here because the backend 
        // NLP Agent RELIES on receiving empty frames to detect when the user has 
        // finished signing (resting) so it can trigger the sentence generation!
        if (liveClientRef.current && isTranslationActiveRef.current) {
            liveClientRef.current.sendSequence(landmarkSequenceRef.current);
        }
    }
  };

  useEffect(() => {
    onResultsRef.current = onResults;
  });

  const handleSendMessage = (e) => {
    e.preventDefault();
    if (!inputText.trim()) return;
    setMessages(prev => [...prev, { id: Date.now(), text: inputText, isLocal: true }]);
    setInputText('');
  };

  const handleMouseDown = (e) => {
    isDraggingRef.current = true;
    startXRef.current = e.clientX;
    startWidthRef.current = chatWidth;
    document.body.style.cursor = 'col-resize';
  };

  const handleMouseMove = (e) => {
    if (!isDraggingRef.current) return;
    const diff = startXRef.current - e.clientX;
    const newWidth = Math.min(Math.max(startWidthRef.current + diff, 300), 800);
    setChatWidth(newWidth);
  };

  const handleMouseUp = () => {
    if (isDraggingRef.current) {
      isDraggingRef.current = false;
      document.body.style.cursor = '';
    }
  };

  return (
    <div 
        className="app-container"
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
    >
      <div className="video-section">
        <div className="video-header">
          <h2><Video size={18} color="var(--accent-color)" /> ASL Interpreter Call</h2>
          <div style={{display: 'flex', alignItems: 'center', gap: '8px'}}>
            <span className="status-indicator" style={{ backgroundColor: isModelLoaded ? 'var(--accent-color)' : '#f59e0b' }}></span>
            <span style={{fontSize: '0.85rem', color: 'var(--text-secondary)'}}>
              {isModelLoaded ? `Holistic Engine Active | ${currentDebugShape}` : 'Loading Holistic Model...'}
            </span>
          </div>
        </div>
        
        <div className={`video-wrapper ${isARActive && activeEffect ? `effect-${activeEffect.type}` : ''}`}>
            {showAirPaintWarning && (
                <div style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', backgroundColor: 'rgba(0,0,0,0.6)', backdropFilter: 'blur(8px)', display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 1000, borderRadius: '24px' }}>
                    <div style={{ background: 'rgba(25, 25, 35, 0.95)', border: '1px solid rgba(255,255,255,0.1)', padding: '24px', borderRadius: '20px', color: 'white', maxWidth: '320px', textAlign: 'center', boxShadow: '0 20px 40px rgba(0,0,0,0.5)' }}>
                        <h3 style={{ margin: '0 0 12px 0', fontSize: '1.2rem', fontWeight: 600 }}>Activate Air Paint?</h3>
                        <p style={{ margin: '0 0 24px 0', fontSize: '0.9rem', color: '#a1a1aa', lineHeight: 1.5 }}>Air Paint mode will temporarily pause ASL Translation.</p>
                        <div style={{ display: 'flex', gap: '12px', justifyContent: 'center' }}>
                            <button onClick={() => setShowAirPaintWarning(false)} style={{ flex: 1, padding: '10px 16px', borderRadius: '12px', border: '1px solid rgba(255,255,255,0.1)', background: 'transparent', color: 'white', cursor: 'pointer', transition: 'all 0.2s ease' }}>Cancel</button>
                            <button onClick={() => { setShowAirPaintWarning(false); setIsAirPaintActive(true); setIsTranslationActive(false); }} style={{ flex: 1, padding: '10px 16px', borderRadius: '12px', border: 'none', background: '#0a84ff', color: 'white', cursor: 'pointer', fontWeight: 'bold', boxShadow: '0 4px 14px rgba(10, 132, 255, 0.4)', transition: 'all 0.2s ease' }}>Proceed</button>
                        </div>
                    </div>
                </div>
            )}
            {/* Live AR Debug Stats */}
            {isARActive && debugStats && (
                <div style={{ position: 'absolute', top: '10px', left: '10px', background: 'rgba(0,0,0,0.6)', color: '#0f0', padding: '5px 10px', borderRadius: '5px', fontSize: '12px', zIndex: 100, fontFamily: 'monospace' }}>
                    {debugStats}
                </div>
            )}
            
            <video 
            ref={videoRef}
            autoPlay 
            playsInline 
            muted 
            className="video-feed"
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
                pointerEvents: 'none'
            }}
          />

          <div className="left-sidebar-controls">
              <button 
                className={`sidebar-btn ${isARActive ? 'active' : ''}`}
                onClick={() => setIsARActive(!isARActive)}
                title="Toggle AR Expressions"
              >
                <Sparkles size={20} />
              </button>
              
              <button 
                className={`sidebar-btn ${isAirPaintActive ? 'active' : ''}`}
                onClick={() => {
                    if (!isAirPaintActive) {
                        setShowAirPaintWarning(true);
                    } else {
                        setIsAirPaintActive(false);
                        setSubtitle("Show an ASL Sign...");
                    }
                }}
                title="Toggle Air Paint"
              >
                <Palette size={20} />
              </button>
              
              {isAirPaintActive && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', alignItems: 'center', background: 'rgba(0,0,0,0.4)', padding: '10px 0', borderRadius: '26px' }}>
                      {['#0a84ff', '#ff2d55', '#30d158', '#ffd60a', '#ffffff'].map(color => (
                          <div 
                              key={color}
                              onClick={() => setPaintColor(color)}
                              style={{
                                  width: '24px', height: '24px', borderRadius: '50%', background: color, cursor: 'pointer',
                                  border: paintColor === color ? '2px solid white' : '2px solid transparent',
                                  boxShadow: paintColor === color ? `0 0 10px ${color}` : 'none'
                              }}
                          />
                      ))}
                      <button 
                        className="sidebar-btn danger"
                        style={{ width: '40px', height: '40px', marginTop: '4px' }}
                        onClick={() => {
                            airPaintHistoryRef.current = [];
                            airPaintParticlesRef.current = [];
                            currentRightPathRef.current = [];
                            currentLeftPathRef.current = [];
                        }}
                        title="Clear Canvas"
                      >
                        <Trash2 size={16} />
                      </button>
                  </div>
              )}
          </div>

          <AREffects activeEffect={activeEffect} />
          
          <div className={`subtitle-bar overlay ${!isTranslationActive ? 'hidden' : ''}`} style={{ display: isAirPaintActive ? 'none' : 'flex' }}>
            <div className={`soundwave-icon ${!isTranslationActive ? 'paused' : ''}`}>
              <div className="soundwave-bar"></div>
              <div className="soundwave-bar"></div>
              <div className="soundwave-bar"></div>
              <div className="soundwave-bar"></div>
              <div className="soundwave-bar"></div>
            </div>
            <div className="subtitle-content">
              <h4>{isTranslationActive ? 'LIVE TRANSLATION' : 'TRANSLATION PAUSED'}</h4>
              <div className="subtitle-text">
                {subtitle}
              </div>
            </div>
          </div>

          <div className="control-pill">
              <button 
                onClick={() => setIsTranslationActive(!isTranslationActive)}
                className={`control-btn ${isTranslationActive ? 'active' : 'danger'}`}
                title="Toggle ASL Translation"
              >
                  <Hand size={20} />
              </button>
              <button 
                onClick={() => setIsMicOn(!isMicOn)}
                className={`control-btn ${isMicOn ? 'active' : ''}`}
                title="Toggle Microphone"
              >
                  {isMicOn ? <Mic size={20} /> : <MicOff size={20} />}
              </button>
              <button 
                onClick={() => setIsVideoOn(!isVideoOn)}
                className={`control-btn ${!isVideoOn ? 'danger' : ''}`}
                title="Toggle Camera"
              >
                  {isVideoOn ? <Video size={20} /> : <VideoOff size={20} />}
              </button>
              <button 
                onClick={() => setIsChatCollapsed(!isChatCollapsed)}
                className={`control-btn ${!isChatCollapsed ? 'active' : ''}`}
                title="Toggle Chat"
              >
                  <MessageSquare size={20} />
              </button>
              <button 
                onClick={() => window.location.reload()}
                className="control-btn end-call"
                title="End Call"
              >
                  <PhoneOff size={20} />
              </button>
          </div>
        </div>
      </div>

      {!isChatCollapsed && (
        <div 
          className="resize-handle" 
          onMouseDown={handleMouseDown}
          title="Drag to resize chat"
        />
      )}

      <div 
        className={`chat-section ${isChatCollapsed ? 'collapsed' : ''}`}
        style={{ '--chat-width': `${chatWidth}px` }}
      >
        <div className="chat-header">
          <h3>Conversation</h3>
          <div className="chat-tabs">
            <button className="chat-tab active">Messages</button>
          </div>
        </div>
        
        <div className="chat-messages">
          {messages.map((msg) => (
            <div key={msg.id} className={`message-wrapper ${msg.isLocal ? 'local' : 'remote'}`}>
              <span className="message-sender">{msg.isLocal ? 'You' : 'Translator Agent'}</span>
              <div className="chat-bubble">
                {msg.text}
              </div>
            </div>
          ))}
        </div>
        
        <form className="chat-input-container" onSubmit={handleSendMessage}>
          <div className="chat-input-wrapper">
            <input 
              type="text" 
              className="chat-input"
              placeholder="Write your message..."
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
            />
            <button type="submit" className="send-button">
              <Send size={16} />
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

export default App;
