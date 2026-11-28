/**
 * Regex slot extraction for the 16 intents. Mirrors the Flutter
 * SlotExtractor and the Python demo: times like "6 baje" / "6:00",
 * durations like "10 minute", day words like "kal", app/contact names.
 */
const KNOWN_APPS = [
    'youtube',
    'whatsapp',
    'instagram',
    'facebook',
    'gmail',
    'maps',
    'chrome',
    'camera',
    'gallery',
    'spotify',
    'telegram',
    'settings',
];
const KNOWN_CITIES = [
    'mumbai',
    'delhi',
    'kolkata',
    'chennai',
    'bangalore',
    'bengaluru',
    'hyderabad',
    'pune',
    'jaipur',
    'lucknow',
    'patna',
    'bhopal',
    'indore',
    'ahmedabad',
    'surat',
    'kanpur',
    'nagpur',
    'goa',
    'shimla',
    'dehradun',
    'chandigarh',
    'amritsar',
    'varanasi',
    'agra',
    'meerut',
];
export function extractSlots(text) {
    const lower = text.toLowerCase();
    const slots = {};
    const cityMatch = /([a-z\u0900-\u097f]+)\s+me\s+(mausam|thand|garmi|barish)/.exec(lower);
    if (cityMatch) {
        slots.city = cityMatch[1];
    }
    else {
        for (const city of KNOWN_CITIES) {
            if (lower.includes(city)) {
                slots.city = city;
                break;
            }
        }
    }
    const time = extractTime(lower);
    if (time)
        slots.time = time;
    if (lower.includes('kal') || lower.includes('tomorrow')) {
        slots.day = 'tomorrow';
    }
    else if (lower.includes('aaj') || lower.includes('today')) {
        slots.day = 'today';
    }
    const minutes = /(\d+)\s*(minute|min|mint)/.exec(lower);
    if (minutes)
        slots.minutes = parseInt(minutes[1], 10);
    for (const app of KNOWN_APPS) {
        if (lower.includes(app)) {
            slots.app = app;
            break;
        }
    }
    if (!slots.app) {
        const m = /([a-z]+)\s+khol/.exec(lower);
        if (m)
            slots.app = m[1];
    }
    const contact = /([A-Za-z\u0900-\u097f]+)\s+ko\s+call/i.exec(text);
    if (contact)
        slots.contact = contact[1];
    return slots;
}
function extractTime(lower) {
    const m = /(\d{1,2})(?::|\s+)?(\d{2})?\s*(baje)?/.exec(lower);
    if (!m)
        return undefined;
    let hour = parseInt(m[1], 10);
    const minute = m[2] ? parseInt(m[2], 10) : 0;
    if (hour > 23 || minute > 59)
        return undefined;
    if (lower.includes('shaam') ||
        lower.includes('raat') ||
        lower.includes('evening') ||
        lower.includes('pm')) {
        if (hour < 12)
            hour += 12;
    }
    if (hour === 12 && (lower.includes('subah') || lower.includes('morning'))) {
        hour = 0;
    }
    return `${String(hour).padStart(2, '0')}:${String(minute).padStart(2, '0')}`;
}
//# sourceMappingURL=slotExtractor.js.map