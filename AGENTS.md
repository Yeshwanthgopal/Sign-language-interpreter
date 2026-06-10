# Sign Language Interpreter Video Call Application
## Agent Architecture & System Design

This document outlines the multi-agent architecture and core use cases for the real-time sign language interpreter application, designed to bridge the communication gap between deaf/hard-of-hearing individuals and their loved ones who do not understand sign language.

---

## Core Use Cases Addressed

Before detailing the agents, we must understand the daily struggles of a deaf person trying to communicate via video call:

1. **Expressing Themselves (Sign to Text/Speech):** The deaf user wants to communicate naturally using sign language. The system must instantly recognize these gestures and convert them into readable text (chat/subtitles) for the hearing person.
2. **Understanding the Other Person (Speech to Text):** When the hearing person speaks, the deaf person needs real-time captions (subtitles) and a chat history to understand what is being said without relying solely on lip-reading, which can be inaccurate over poor video connections.
3. **Grammar Translation (Contextual Bridging):** Sign language has its own distinct syntax and grammar, which doesn't map 1:1 to spoken English. A direct word-for-word translation can sound broken or robotic. The system must restructure the signed concepts into natural, conversational sentences.
4. **Keeping up with the Flow of Conversation:** In a video call, looking away at a chat window can break eye contact. Subtitles directly beneath the video feed allow the users to read while maintaining a connection, while the chat window on the side serves as a persistent history of the conversation.
5. **Expressing Emotion Quickly (AR Reactions):** Sometimes a simple gesture (like a thumbs up, a heart, or a wave) should be expressed visually rather than just translated to text. The system should recognize these specific gestures and trigger AR visual effects (similar to FaceTime reactions) on the video stream to convey emotion instantly.

---

## Agent Architecture

To achieve this seamless real-time experience, the application relies on a system of specialized, interacting AI agents:

### 1. Vision & Gesture Recognition Agent (Sign2Text Agent)
* **Role:** The "Eyes" of the system for the hearing person.
* **Responsibilities:**
  * Continuously analyzes the live video feed from the left-side panel.
  * Tracks hand landmarks, facial expressions, and body posture (critical for sign language nuance).
  * Translates gestures into raw text vocabulary in real-time.
  * Detects specific macro-gestures (e.g., heart shape with hands, wave, thumbs up/down, peace sign for party) and dispatches AR effect triggers.
* **Technology Stack:** MediaPipe, OpenCV, Custom Deep Learning Models (e.g., Spatial-Temporal Graph Convolutional Networks).

### 2. Natural Language Processing Agent (Context & Grammar Agent)
* **Role:** The "Brain" bridging the language barrier.
* **Responsibilities:**
  * Takes the raw, often disjointed vocabulary from the Vision Agent.
  * Understands the context of the ongoing conversation.
  * Restructures the words into grammatically correct, natural-sounding conversational sentences.
  * Sends the finalized sentences to the Chat UI and Subtitle UI.
* **Technology Stack:** LLMs optimized for low-latency translation and context retention.

### 3. Speech Recognition Agent (Audio2Text Agent)
* **Role:** The "Ears" of the system for the deaf person.
* **Responsibilities:**
  * Listens to the audio feed of the hearing participant.
  * Performs high-speed, accurate Speech-to-Text (STT) transcription.
  * Filters out background noise and handles conversational interruptions.
  * Streams the transcribed text directly to the deaf user's screen as subtitles and chat bubbles.
* **Technology Stack:** Whisper API, Web Speech API, or specialized real-time STT models.

### 4. UI/UX Synchronization Agent (Frontend Coordinator)
* **Role:** The "Director" managing the user experience.
* **Responsibilities:**
  * Manages the split-screen layout: Live video stream on the left, persistent chat interface on the right.
  * Handles the timing and rendering of subtitles directly below the video feed to ensure they sync with the gestures or speech.
  * Manages chat bubble states (e.g., showing a "translating..." typing indicator while the NLP agent processes complex signs).
  * Renders AR visual effects overlaying the video feed when specific gesture triggers (heart, wave, party, like, dislike) are received from the Vision Agent.

### 5. Text-to-Speech Agent (Optional/Enhancement)
* **Role:** The "Voice" of the deaf person.
* **Responsibilities:**
  * Takes the finalized, grammatically correct sentences from the NLP Agent.
  * Synthesizes a natural-sounding voice to speak the translated text aloud for the hearing person.
  * *Benefit:* Allows the hearing person to look away from the screen momentarily without missing the conversation.

---

## The Data Flow (How it Works Together)

**Deaf User Signs ➔ Hearing User Reads:**
1. **Camera Feed** ➔ **Vision Agent** extracts raw signs.
2. **Vision Agent** ➔ **NLP Agent** processes raw signs into a natural sentence.
3. **NLP Agent** ➔ **UI Agent** displays the sentence as a chat bubble and subtitle.
4. *(Optional)* **NLP Agent** ➔ **TTS Agent** speaks the sentence aloud.

**Hearing User Speaks ➔ Deaf User Reads:**
1. **Microphone Feed** ➔ **Speech Agent** transcribes audio to text.
2. **Speech Agent** ➔ **UI Agent** displays text instantly as subtitles and chat bubbles for the deaf user.
