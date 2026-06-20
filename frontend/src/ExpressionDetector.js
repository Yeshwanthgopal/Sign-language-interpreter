export class ExpressionDetector {
    // FaceMesh Landmark Indices
    static L_MOUTH_CORNER = 61;
    static R_MOUTH_CORNER = 291;
    static TOP_LIP = 13;
    static BOTTOM_LIP = 14;
    
    static L_INNER_BROW = 107;
    static R_INNER_BROW = 336;
    
    static L_CHEEK = 234;
    static R_CHEEK = 454;

    static getDistance(p1, p2) {
        return Math.sqrt(Math.pow(p1.x - p2.x, 2) + Math.pow(p1.y - p2.y, 2));
    }

    static detectExpression(faceLandmarks) {
        if (!faceLandmarks || faceLandmarks.length < 468) return null;

        const lMouth = faceLandmarks[this.L_MOUTH_CORNER];
        const rMouth = faceLandmarks[this.R_MOUTH_CORNER];
        const topLip = faceLandmarks[this.TOP_LIP];
        const bottomLip = faceLandmarks[this.BOTTOM_LIP];
        const lBrow = faceLandmarks[this.L_INNER_BROW];
        const rBrow = faceLandmarks[this.R_INNER_BROW];
        const lCheek = faceLandmarks[this.L_CHEEK];
        const rCheek = faceLandmarks[this.R_CHEEK];

        // Normalize distances by face width so it works regardless of distance from camera
        const faceWidth = this.getDistance(lCheek, rCheek);
        if (faceWidth === 0) return null;

        // --- NEW: HEAD TURN SAFETY LOCK ---
        // 2D distance math blows up when the face is turned due to perspective distortion.
        // Compare distance from nose to left cheek vs nose to right cheek.
        const nose = faceLandmarks[1];
        const distLeft = this.getDistance(nose, lCheek);
        const distRight = this.getDistance(nose, rCheek);
        const turnRatio = distLeft / distRight;
        
        // If the ratio is heavily skewed, the head is turned sideways. 
        // We must return null to prevent completely random false triggers.
        if (turnRatio < 0.6 || turnRatio > 1.6) {
            return null; 
        }

        // Get head position for AR effects (using right forehead landmark)
        const rForehead = faceLandmarks[284]; // Approximately top right of head

        // 1. Kiss Detection Math
        const mouthWidth = this.getDistance(lMouth, rMouth);
        const mouthHeight = this.getDistance(topLip, bottomLip);
        const normMouthWidth = mouthWidth / faceWidth;
        const normMouthHeight = mouthHeight / faceWidth;
        
        // 2. Mad Detection Math
        const browDist = this.getDistance(lBrow, rBrow);
        const normBrowDist = browDist / faceWidth;
        
        // 3. Cry Detection Math
        const mouthCornerY = (lMouth.y + rMouth.y) / 2;
        const lipCenterY = (topLip.y + bottomLip.y) / 2;
        const normFrownDrop = (mouthCornerY - lipCenterY) / faceWidth;

        // --- NEW: Precise Feature Tracking for Advanced AR ---
        const leftEye = faceLandmarks[145]; // Lower left eyelid
        const rightEye = faceLandmarks[374]; // Lower right eyelid
        const mouthCenter = {
            x: (faceLandmarks[13].x + faceLandmarks[14].x) / 2,
            y: (faceLandmarks[13].y + faceLandmarks[14].y) / 2
        };

        // For debugging calibration
        const stats = {
            width: normMouthWidth.toFixed(3),
            height: normMouthHeight.toFixed(3),
            brow: normBrowDist.toFixed(3),
            frown: normFrownDrop.toFixed(3)
        };

        // Check Kiss: User resting width is 0.363. A pucker pulls it down to 0.310.
        // Midpoint threshold is 0.336.
        if (normMouthWidth < 0.336) {
            return { type: 'kiss', headPos: rForehead, leftEye, rightEye, mouthCenter, stats };
        }

        // Check Mad: User resting brow is 0.233. Frowning/scowling brings it to 0.213.
        // Midpoint threshold is 0.220.
        if (normBrowDist < 0.220) {
            return { type: 'mad', headPos: rForehead, leftEye, rightEye, mouthCenter, stats };
        }

        // Check Cry: User resting frown is -0.011. Sad brings it UP to -0.001.
        // Midpoint threshold is -0.006.
        // (Note: Kiss brings it to 0.005, but Kiss is caught first by the width check above).
        if (normFrownDrop > -0.006 && normMouthHeight < 0.10) {
            return { type: 'cry', headPos: rForehead, leftEye, rightEye, mouthCenter, stats };
        }

        return { type: null, headPos: rForehead, leftEye, rightEye, mouthCenter, stats };
    }
}
