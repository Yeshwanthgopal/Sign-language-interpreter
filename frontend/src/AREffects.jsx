import React, { useEffect, useState } from 'react';
import './AREffects.css';

// Premium SVG Tear
const TearDropSVG = () => (
    <svg viewBox="0 0 24 24" width="20" height="30" fill="#a5d8ff" opacity="0.8">
       <path d="M12 2c0 0-7 9.878-7 14 0 3.866 3.134 7 7 7s7-3.134 7-7c0-4.122-7-14-7-14z"/>
    </svg>
);

// Premium SVG Heart
const PremiumHeartSVG = () => (
    <svg viewBox="0 0 24 24" width="35" height="35" fill="#ff4d4f" opacity="0.9">
       <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
    </svg>
);

export const AREffects = ({ activeEffect }) => {
    const [particles, setParticles] = useState([]);

    useEffect(() => {
        if (!activeEffect || activeEffect.type === 'mad') {
            setParticles([]);
            return;
        }

        const type = activeEffect.type;
        
        // Crying generates tears rapidly, kissing generates hearts slowly
        const intervalTime = type === 'cry' ? 80 : 300; 
        const maxParticles = type === 'cry' ? 30 : 15; 
        
        const interval = setInterval(() => {
            setParticles(prev => {
                const isLeftEye = Math.random() > 0.5;
                const duration = type === 'cry' ? Math.random() * 0.4 + 0.6 : Math.random() * 1.5 + 2;

                return [
                    ...prev.slice(-(maxParticles - 1)),
                    {
                        id: Date.now() + Math.random(),
                        source: type === 'cry' ? (isLeftEye ? 'leftEye' : 'rightEye') : 'mouth',
                        duration: duration,
                        delay: Math.random() * 0.1,
                        type: type
                    }
                ];
            });
        }, intervalTime);

        return () => clearInterval(interval);
    }, [activeEffect?.type]);

    if (!activeEffect || !activeEffect.type) return null;

    const { type, headPos, leftEye, rightEye, mouthCenter } = activeEffect;

    // Helper to convert MediaPipe coords (0 to 1) to CSS strings, accounting for video mirror
    const toCSSPos = (lm) => {
        if (!lm) return { left: '50%', top: '50%' };
        return {
            left: `calc(${(1 - lm.x) * 100}%)`,
            top: `calc(${lm.y * 100}%)`
        };
    };

    const headCSS = toCSSPos(headPos);
    // Offset anger mark slightly up and to the side of the forehead
    const angerMarkCSS = { left: `calc(${headCSS.left} + 20px)`, top: `calc(${headCSS.top} - 40px)` };

    return (
        <div className={`ar-effect-container ${type}-vignette`}>
            
            {/* Mad Animation Overlay */}
            {type === 'mad' && (
                <div 
                    className="annoyed-mark" 
                    style={angerMarkCSS}
                >
                    💢
                </div>
            )}

            {/* Render dynamic particles spawned from exact facial landmarks */}
            {particles.map(p => {
                let positionCSS = { left: '50%', top: '50%' };
                
                if (p.source === 'leftEye') positionCSS = toCSSPos(leftEye);
                if (p.source === 'rightEye') positionCSS = toCSSPos(rightEye);
                if (p.source === 'mouth') positionCSS = toCSSPos(mouthCenter);

                return (
                    <div 
                        key={p.id} 
                        className={`particle ${p.type === 'cry' ? 'tear' : 'premium-heart'}`}
                        style={{
                            ...positionCSS,
                            animationDuration: `${p.duration}s`,
                            animationDelay: `${p.delay}s`
                        }}
                    >
                        {p.type === 'cry' ? <TearDropSVG /> : <PremiumHeartSVG />}
                    </div>
                );
            })}
        </div>
    );
};
