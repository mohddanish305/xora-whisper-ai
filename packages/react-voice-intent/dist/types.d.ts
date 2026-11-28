/** Shared types for react-voice-intent. */
export type Intent = 'answer_call' | 'cancel_alarm' | 'end_call' | 'get_date' | 'get_time' | 'get_weather' | 'hold_call' | 'make_call' | 'mute_call' | 'open_app' | 'reject_call' | 'set_alarm' | 'set_timer' | 'start_stopwatch' | 'stop_stopwatch' | 'unknown';
export interface IntentPrediction {
    intent: Intent;
    confidence: number;
    /** Same fallback rule as the training notebook and the Flutter package:
     *  below 0.70 confidence, or `unknown`, never run a device action. */
    isActionable: boolean;
}
export interface Slots {
    time?: string;
    day?: 'today' | 'tomorrow';
    minutes?: number;
    app?: string;
    contact?: string;
    city?: string;
}
export interface VoiceExchange {
    userText: string;
    intent: Intent;
    confidence: number;
    reply: string;
    slots: Slots;
}
export type VoiceGender = 'female' | 'male';
export interface VoiceChoice {
    gender: VoiceGender;
    /** 'hi-IN' (default) or 'en-IN'. */
    language: string;
}
/** What the host app does with an intent. Same contract as Flutter's
 *  DeviceActions: real alarm/timer/app actions live in the app, not in
 *  this package. Call control is intentionally absent — a web app cannot
 *  answer or cut a real phone call; call intents only get a voice reply. */
export interface DeviceActions {
    setAlarm(time: string, day?: 'today' | 'tomorrow'): void | Promise<void>;
    cancelAlarm(): void | Promise<void>;
    setTimer(minutes: number): void | Promise<void>;
    startStopwatch(): void | Promise<void>;
    stopStopwatch(): void | Promise<void>;
    openApp(app: string): void | Promise<void>;
    currentTime(): string;
    currentDate(): string;
    getWeather(city?: string): string | Promise<string>;
}
//# sourceMappingURL=types.d.ts.map