// climbing_project/ESP_driver/src/main.cpp
#include <Arduino.h>
#include <vector>
#include <cstring>
#include <Adafruit_NeoPixel.h>
#include <SPI.h>

#define NEOPIXEL_PIN 48
#define NEOPIXEL_COUNT 1

Adafruit_NeoPixel pixel(NEOPIXEL_COUNT, NEOPIXEL_PIN, NEO_GRB + NEO_KHZ800);


#define LASER_CONTROL_PIN 18
#define DAC_CS_PIN 10  // Chip Select for MCP4822. Connect LDAC to GND for immediate update.

static const uint32_t BAUD_RATE = 115200;
static const uint16_t DAC_MIN = 0;
static const uint16_t DAC_MAX = 4095;
static const unsigned long HEARTBEAT_INTERVAL_MS = 1000;

//killswitch 
// --- Safety timeouts (ms) ---
static const unsigned long ARM_TIMEOUT_MS      = 10000; // auto-disarm if no commands for 10s
static const unsigned long MAX_LASER_ON_MS     = 4000;  // hard cap for single continuous ON

// --- Safety state ---
static bool armed = false;                 // must be true to ever turn laser ON
static bool laserEnabled = false;          // laser currently ON
static unsigned long lastCommandTime = 0;  // last time we got a valid command from host
static unsigned long laserOnSince = 0;     // when we turned laser ON for current draw


// Drawing step timing (controls speed)
static const unsigned long STEP_INTERVAL_MS = 8; // 8 ms between waypoints -> smooth & reasonably fast

// Limits
static const size_t MAX_CMD_QUEUE = 64;
static const size_t MAX_WAYPOINTS = 128;

struct Cmd {
    uint16_t x;
    uint16_t y;
    char shape; // 'C' circle, 'X' cross, 'S' square, 'T' triangle
    uint16_t size; // diameter in DAC units
};

static char lineBuffer[96];
static size_t linePos = 0;

static unsigned long lastHeartbeat = 0;
static bool ledState = false;

// Command queue
static Cmd cmdQueue[MAX_CMD_QUEUE];
static size_t queueHead = 0;
static size_t queueTail = 0;
static bool queueEmpty = true;

// Active drawing waypoints
struct WP {
    uint16_t x;
    uint16_t y;
};
static WP waypoints[MAX_WAYPOINTS];
static size_t wpCount = 0;
static size_t wpIndex = 0;
static unsigned long lastStepTime = 0;
static bool drawing = false;

void setPixel(uint8_t r, uint8_t g, uint8_t b) {
    pixel.setPixelColor(0, pixel.Color(r, g, b));
    pixel.show();
}

// --- MCP4822 DAC writes ---
void writeToDAC(uint16_t x, uint16_t y) {
    // clamp
    if (x > DAC_MAX) x = DAC_MAX;
    if (y > DAC_MAX) y = DAC_MAX;

    // MCP4822 Command:
    // Bit 15: 0=A, 1=B
    // Bit 14: Reserved
    // Bit 13: 1=Gain 1x, 0=Gain 2x
    // Bit 12: 1=Active, 0=Shutdown
    // Bits 11-0: Data

    // Channel A (X)
    uint16_t outA = 0x3000 | (x & 0x0FFF);
    digitalWrite(DAC_CS_PIN, LOW);
    SPI.transfer16(outA);
    digitalWrite(DAC_CS_PIN, HIGH);

    // Channel B (Y)
    uint16_t outB = 0xB000 | (y & 0x0FFF);
    digitalWrite(DAC_CS_PIN, LOW);
    SPI.transfer16(outB);
    digitalWrite(DAC_CS_PIN, HIGH);

    // Also echo to Serial for debugging (optional, can be noisy)
    // Serial.printf("DAC_MOVE %u,%u\r\n", x, y);
}
// ----------------------------------------------------------------

// Simple circular buffer queue helpers
bool enqueueCmd(const Cmd &c) {
    size_t nextTail = (queueTail + 1) % MAX_CMD_QUEUE;
    if (nextTail == queueHead && !queueEmpty) {
        // full
        return false;
    }
    cmdQueue[queueTail] = c;
    queueTail = nextTail;
    queueEmpty = false;
    return true;
}
bool hasCmd() {
    return !queueEmpty;
}
Cmd dequeueCmd() {
    Cmd c = cmdQueue[queueHead];
    queueHead = (queueHead + 1) % MAX_CMD_QUEUE;
    if (queueHead == queueTail) queueEmpty = true;
    return c;
}

// Create waypoints for a circle (approx polygon), square, or cross
size_t build_waypoints_circle(uint16_t cx, uint16_t cy, uint16_t diameter) {
    size_t n = 20; // points around circle; tradeoff speed vs smoothness
    if (n > MAX_WAYPOINTS) n = MAX_WAYPOINTS;
    float r = diameter * 0.5f;
    for (size_t i = 0; i < n; ++i) {
        float t = (float)i / (float)n * 2.0f * 3.14159265358979323846f;
        float fx = cx + r * cos(t);
        float fy = cy + r * sin(t);
        if (fx < 0) fx = 0;
        if (fy < 0) fy = 0;
        if (fx > DAC_MAX) fx = DAC_MAX;
        if (fy > DAC_MAX) fy = DAC_MAX;
        waypoints[i].x = (uint16_t)round(fx);
        waypoints[i].y = (uint16_t)round(fy);
    }
    // return to the first point so the outline closes
    waypoints[n] = waypoints[0];
    return n + 1;
}

static uint16_t clampDac(float v) {
    if (v < 0) return 0;
    if (v > DAC_MAX) return DAC_MAX;
    return (uint16_t)round(v);
}

// Closed outline through nVerts vertices: stepsPerEdge points along each edge,
// then back to the first vertex.
size_t build_waypoints_polygon(const float *vx, const float *vy, size_t nVerts, int stepsPerEdge) {
    size_t idx = 0;
    for (size_t k = 0; k < nVerts; ++k) {
        size_t next = (k + 1) % nVerts;
        for (int s = 0; s < stepsPerEdge && idx < MAX_WAYPOINTS - 1; ++s) {
            float alpha = (float)s / (float)stepsPerEdge;
            waypoints[idx].x = clampDac(vx[k] * (1.0f - alpha) + vx[next] * alpha);
            waypoints[idx].y = clampDac(vy[k] * (1.0f - alpha) + vy[next] * alpha);
            idx++;
        }
    }
    waypoints[idx].x = clampDac(vx[0]);
    waypoints[idx].y = clampDac(vy[0]);
    return idx + 1;
}

size_t build_waypoints_triangle(uint16_t cx, uint16_t cy, uint16_t diameter) {
    // Equilateral triangle inscribed in the circle of the given diameter
    const float PI_F = 3.14159265358979323846f;
    float r = diameter * 0.5f;
    float vx[3], vy[3];
    for (int k = 0; k < 3; ++k) {
        float t = PI_F / 2.0f + (float)k * 2.0f * PI_F / 3.0f;
        vx[k] = cx + r * cos(t);
        vy[k] = cy + r * sin(t);
    }
    return build_waypoints_polygon(vx, vy, 3, 8);
}

size_t build_waypoints_square(uint16_t cx, uint16_t cy, uint16_t diameter) {
    float half = diameter * 0.5f;
    float vx[4] = {cx - half, cx + half, cx + half, cx - half};
    float vy[4] = {cy - half, cy - half, cy + half, cy + half};
    return build_waypoints_polygon(vx, vy, 4, 6);
}

size_t build_waypoints_cross(uint16_t cx, uint16_t cy, uint16_t diameter) {
    // Two lines crossing: we create short sequences along each line
    float half = diameter * 0.5f;
    size_t idx = 0;
    // line 1: top-left -> bottom-right
    for (int s = 0; s < 12 && idx < MAX_WAYPOINTS; ++s) {
        float alpha = (float)s / 11.0f;
        float fx = (cx - half) * (1.0f - alpha) + (cx + half) * alpha;
        float fy = (cy - half) * (1.0f - alpha) + (cy + half) * alpha;
        waypoints[idx].x = (uint16_t)round(fx);
        waypoints[idx].y = (uint16_t)round(fy);
        idx++;
    }
    // small gap then line 2: bottom-left -> top-right
    for (int s = 0; s < 12 && idx < MAX_WAYPOINTS; ++s) {
        float alpha = (float)s / 11.0f;
        float fx = (cx - half) * (1.0f - alpha) + (cx + half) * alpha;
        float fy = (cy + half) * (1.0f - alpha) + (cy - half) * alpha;
        waypoints[idx].x = (uint16_t)round(fx);
        waypoints[idx].y = (uint16_t)round(fy);
        idx++;
    }
    return idx;
}

void startDrawingFromCmd(const Cmd &c) {
    wpCount = 0;
    wpIndex = 0;
    if (c.shape == 'C') {
        wpCount = build_waypoints_circle(c.x, c.y, c.size);
    } else if (c.shape == 'S') {
        wpCount = build_waypoints_square(c.x, c.y, c.size);
    } else if (c.shape == 'X') {
        wpCount = build_waypoints_cross(c.x, c.y, c.size);
    } else if (c.shape == 'T') {
        wpCount = build_waypoints_triangle(c.x, c.y, c.size);
    } else {
        waypoints[0].x = c.x;
        waypoints[0].y = c.y;
        wpCount = 1;
    }

    if (wpCount > 0) {
        drawing = true;
        lastStepTime = millis();
        if (armed) {
            digitalWrite(LASER_CONTROL_PIN, HIGH);
            laserEnabled = true;
            laserOnSince = millis();
            setPixel(40, 0, 0); // red during drawing
        } else {
            digitalWrite(LASER_CONTROL_PIN, LOW);
            laserEnabled = false;
            Serial.println("SAFETY: drawing while DISARMED (mirror-only)");
            setPixel(0, 0, 40); // blue-ish for mirror-only, if you want
        }
    } else {
        drawing = false;
    }
}

void processDrawing() {
    if (!drawing) return;
    unsigned long now = millis();
    if ((now - lastStepTime) < STEP_INTERVAL_MS) return;
    lastStepTime = now;

    if (wpIndex < wpCount) {
        writeToDAC(waypoints[wpIndex].x, waypoints[wpIndex].y);
        wpIndex++;
    } else {
        // finished current drawing
        drawing = false;
        if (laserEnabled) {
            digitalWrite(LASER_CONTROL_PIN, LOW);
            laserEnabled = false;
        }
        // turn off; heartbeat will resume and blink green in idle
        setPixel(0, 0, 0);
    }
}

bool parseLineToCmd(const char *line, Cmd &out) {
    // Expect format: "X,Y,TYPE,SZ"
    // Use strtok/strtol to be robust
    char tmp[96];
    strncpy(tmp, line, sizeof(tmp)-1);
    tmp[sizeof(tmp)-1] = '\0';

    char *p = strtok(tmp, ",");
    if (!p) return false;
    long lx = strtol(p, nullptr, 10);

    p = strtok(nullptr, ",");
    if (!p) return false;
    long ly = strtol(p, nullptr, 10);

    p = strtok(nullptr, ",");
    if (!p) return false;
    char typeChar = p[0];

    p = strtok(nullptr, ",");
    if (!p) return false;
    long lsz = strtol(p, nullptr, 10);

    if (lx < 0) lx = 0;
    if (ly < 0) ly = 0;
    if (lsz < 0) lsz = 1;

    if (lx > DAC_MAX) lx = DAC_MAX;
    if (ly > DAC_MAX) ly = DAC_MAX;
    if (lsz > DAC_MAX) lsz = DAC_MAX;

    out.x = (uint16_t)lx;
    out.y = (uint16_t)ly;
    out.shape = typeChar;
    out.size = (uint16_t)lsz;
    return true;
}

void disarmLaser() {
    armed = false;
    laserEnabled = false;
    digitalWrite(LASER_CONTROL_PIN, LOW);
    // Stop any ongoing drawing
    drawing = false;
    wpCount = 0;
    wpIndex = 0;
    Serial.println("SAFETY: DISARM");
}

void armLaser() {
    armed = true;
    lastCommandTime = millis();
    Serial.println("SAFETY: ARM");
}

void killAll() {
    // Full emergency kill: disarm + clear queue
    disarmLaser();
    queueHead = queueTail = 0;
    queueEmpty = true;
    Serial.println("SAFETY: KILL - queue cleared");
}

void handleSerialInput() {
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\r') continue;
        if (c == '\n') {
            lineBuffer[linePos] = '\0';
            if (linePos > 0) {
                // Record that we heard *something* from host
                lastCommandTime = millis();

                // 1) Check for safety text commands first
                if (strcmp(lineBuffer, "ARM") == 0) {
                    armLaser();
                } else if (strcmp(lineBuffer, "DISARM") == 0) {
                    disarmLaser();
                } else if (strcmp(lineBuffer, "KILL") == 0) {
                    killAll();
                } else {
                    // 2) Otherwise treat as shape command
                    Cmd cmd;
                    if (parseLineToCmd(lineBuffer, cmd)) {
                        if (!enqueueCmd(cmd)) {
                            Serial.println("WARN: cmd queue full, dropped cmd");
                        } else {
                            Serial.printf("QUEUED %u,%u,%c,%u\r\n", cmd.x, cmd.y, cmd.shape, cmd.size);
                        }
                    } else {
                        Serial.printf("WARN: invalid cmd '%s'\r\n", lineBuffer);
                    }
                }
            }
            linePos = 0;
        } else {
            if (linePos < sizeof(lineBuffer)-1) {
                lineBuffer[linePos++] = c;
            } else {
                // overflow: reset
                linePos = 0;
            }
        }
    }
}

void safetyWatchdog() {
    unsigned long now = millis();

    // 1) Auto-disarm if armed but no commands for a while
    if (armed && (now - lastCommandTime > ARM_TIMEOUT_MS)) {
        Serial.println("SAFETY: auto-disarm due to inactivity");
        disarmLaser();
    }

    // 2) Hard cap on laser ON duration (in case drawing logic gets stuck)
    if (laserEnabled && (now - laserOnSince > MAX_LASER_ON_MS)) {
        Serial.println("SAFETY: max laser ON time exceeded, forcing OFF");
        digitalWrite(LASER_CONTROL_PIN, LOW);
        laserEnabled = false;
        drawing = false;
        wpCount = 0;
        wpIndex = 0;
    }
}

void heartbeat() {
    static unsigned long last = 0;
    static bool on = false;

    if (drawing) return; // no heartbeat during drawing

    unsigned long now = millis();
    if (now - last > 1000) {
        last = now;
        on = !on;
        if (on) setPixel(0, 40, 0);  // green
        else    setPixel(0, 0, 0);
    }
}
void setup() {
    pinMode(LASER_CONTROL_PIN, OUTPUT);
    digitalWrite(LASER_CONTROL_PIN, LOW); // laser safe-off

    pinMode(DAC_CS_PIN, OUTPUT);
    digitalWrite(DAC_CS_PIN, HIGH);

    Serial.begin(115200);
    delay(200);
    Serial.println("BOOT: ESP32-S3 laser driver");

    SPI.begin(); // Standard S3 pins: SCK=12, MOSI=11 (MISO=13 unused)
    SPI.beginTransaction(SPISettings(20000000, MSBFIRST, SPI_MODE0));

    pixel.begin();
    pixel.setBrightness(40);

    // Boot indicator
    setPixel(0, 0, 255); // blue
    delay(300);
    setPixel(0, 0, 0);
    Serial.println("ESP32 Laser Driver v1 - shape protocol");
}

void loop() {
    // 1) read serial into queue
    handleSerialInput();

    // 2) if not currently drawing and have queued commands, start next
    if (!drawing && hasCmd()) {
        Cmd next = dequeueCmd();
        startDrawingFromCmd(next);
    }

    // 3) step drawing
    processDrawing();

    // 4) heartbeat
    heartbeat();
   
    // 5) safety
    safetyWatchdog();    
}
