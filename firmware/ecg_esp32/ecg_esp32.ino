// AD8232 -> ESP32 -> on-device arrhythmia classification (TFLite Micro, int8)
//
// Wiring:  AD8232 OUTPUT -> GPIO34 (ADC1)   LO+ -> GPIO32   LO- -> GPIO33
//          3.3V -> 3.3V   GND -> GND   (SDN -> 3.3V or leave floating)
// Library: "Chirale_TensorFlowLite" (Arduino Library Manager) | Board: ESP32 Dev Module
// Run python src/export_tflite.py first: it generates model_data.h next to this file.
//
// Serial (115200): prints  "beat HR=72 class=N conf=0.98"   and, if STREAM=1, raw samples.
#include <Chirale_TensorFlowLite.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include "model_data.h"

#define PIN_ECG 34
#define PIN_LOP 32
#define PIN_LON 33
#define STREAM 1       // 1 = also print filtered samples for the Serial Plotter
#define DEBUG_RPEAK 1    

const char* CLASS_NAME[5] = {"N", "S", "V", "F", "Q"};   // Q = others (paced / unclassifiable)
const int BUF = 512;                         // ring buffer (power of 2)

// ---------- model ----------
constexpr int ARENA = 60 * 1024;
alignas(16) static uint8_t arena[ARENA];
tflite::AllOpsResolver resolver;
tflite::MicroInterpreter* interp;
TfLiteTensor *t_sig, *t_rr, *t_out;

// ---------- DSP state ----------
float zs[N_SOS][2];                          // biquad states
float sig[BUF]; volatile uint32_t head = 0;  // total samples written
hw_timer_t* timer; volatile bool tick = false;

float biquad_bp(float x) {                   // same filter as common.py (causal)
  for (int s = 0; s < N_SOS; s++) {
    float y = SOS_COEF[s][0] * x + zs[s][0];
    zs[s][0] = SOS_COEF[s][1] * x - SOS_COEF[s][3] * y + zs[s][1];
    zs[s][1] = SOS_COEF[s][2] * x - SOS_COEF[s][4] * y;
    x = y;
  }
  return x;
}
void IRAM_ATTR onTimer() { tick = true; }

// ---------- R-peak detector (derivative-energy + adaptive threshold) ----------
float prev = 0, env = 0, thr = 0, sigmax = 0;
const int REFRACT = 0.25 * ECG_FS;   // 250 ms
#if DEBUG_RPEAK
uint32_t totalCandidates = 0;
uint32_t totalDetectedPeaks = 0;
uint32_t totalClassifications = 0;
#endif

int64_t last_r = -1000000, cand_idx = -1; float cand_val = 0;
int64_t r_hist[9]; int rr_n = 0;             // recent R positions
float rr_hist[8]; int rrh_n = 0;
int64_t pending_r = -1, prev_r = -1; float pend_pre_rr = 0.8f, pend_mean = 0.8f;

float S(int64_t i) { return sig[(uint32_t)i & (BUF - 1)]; }

float zh[8][ECG_WIN]; int zh_n = 0, zh_i = 0;     // z-scored windows of the previous 8 beats (patient-adaptive template)

void classify(int64_t r, float pre_rr, float post_rr, float mean_rr) {
  static float z[ECG_WIN], tm[ECG_WIN];
  // gather + z-score the 192-sample window around R

  #if DEBUG_RPEAK
totalClassifications++;
Serial.printf("[CLASSIFY ENTER] count=%lu | R=%lld\n",
             (unsigned long)totalClassifications,
             (long long)r);
#endif
  float m = 0, v = 0;
  for (int i = 0; i < ECG_WIN; i++) m += S(r - ECG_PRE + i);
  m /= ECG_WIN;
  for (int i = 0; i < ECG_WIN; i++) { float d = S(r - ECG_PRE + i) - m; v += d * d; }
  float sd = sqrtf(v / ECG_WIN) + 1e-6f;
  for (int i = 0; i < ECG_WIN; i++) z[i] = (S(r - ECG_PRE + i) - m) / sd;
  // template = per-sample median of the previous (up to 8) beats; with <3 beats of history, template = this beat
  if (zh_n >= 3) {
    for (int i = 0; i < ECG_WIN; i++) {
      float a[8]; for (int k = 0; k < zh_n; k++) a[k] = zh[k][i];
      for (int k = 1; k < zh_n; k++) { float x = a[k]; int j = k - 1; while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; } a[j + 1] = x; }
      tm[i] = (zh_n & 1) ? a[zh_n / 2] : 0.5f * (a[zh_n / 2 - 1] + a[zh_n / 2]);
    }
  } else { for (int i = 0; i < ECG_WIN; i++) tm[i] = z[i]; }
  float sc = t_sig->params.scale; int zp = t_sig->params.zero_point;
  for (int i = 0; i < ECG_WIN; i++) {                     // input layout (192, 2): [z, z - template]
    int q0 = lroundf(z[i] / sc + zp), q1 = lroundf((z[i] - tm[i]) / sc + zp);
    t_sig->data.int8[2 * i]     = (int8_t)constrain(q0, -128, 127);
    t_sig->data.int8[2 * i + 1] = (int8_t)constrain(q1, -128, 127);
  }
  memcpy(zh[zh_i], z, sizeof(z)); zh_i = (zh_i + 1) & 7; if (zh_n < 8) zh_n++;   // push AFTER building the template
  float rrf[4] = {pre_rr, post_rr, pre_rr / mean_rr, post_rr / mean_rr};
  for (int i = 0; i < 4; i++) {
    float c = constrain(rrf[i], 0.f, 3.f);
    int q = lroundf(c / t_rr->params.scale + t_rr->params.zero_point);
    t_rr->data.int8[i] = (int8_t)constrain(q, -128, 127);
  }
 #if DEBUG_RPEAK
Serial.println("[INVOKE] Running model...");
#endif

if (interp->Invoke() != kTfLiteOk) {
  Serial.println("[INVOKE FAILED]");
  return;
}

#if DEBUG_RPEAK
Serial.println("[INVOKE SUCCESS]");
#endif

  int best = 0; float bs = -1e9, bp = 0;
  for (int c = 0; c < 5; c++) {
    float p = (t_out->data.int8[c] - t_out->params.zero_point) * t_out->params.scale;
    float sco = logf(p + 1e-7f) + CLASS_BIAS[c];          // bias-tuned decision
    if (sco > bs) { bs = sco; best = c; bp = p; }
  }
  #if DEBUG_RPEAK
Serial.printf("[RESULT] HR=%d | CLASS=%s | CONF=%.4f | winner=%d\n",
              (int)(60.f / pre_rr),
              CLASS_NAME[best],
              bp,
              best);
#endif

Serial.printf("beat HR=%d class=%s conf=%.2f\n",
              (int)(60.f / pre_rr),
              CLASS_NAME[best],
              bp);
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LOP, INPUT); pinMode(PIN_LON, INPUT);
  analogReadResolution(12); analogSetPinAttenuation(PIN_ECG, ADC_11db);

  static tflite::MicroInterpreter si(tflite::GetModel(g_model), resolver, arena, ARENA);
  interp = &si;
  if (interp->AllocateTensors() != kTfLiteOk) { Serial.println("arena too small"); while (1); }
  // find inputs by rank (3-D = beat window, 2-D = RR features)
  for (int i = 0; i < 2; i++) {
    TfLiteTensor* t = interp->input(i);
    if (t->dims->size == 3) t_sig = t; else t_rr = t;
  }
  t_out = interp->output(0);
  Serial.printf("model %u B, arena used %u B\n", g_model_len, (unsigned)interp->arena_used_bytes());
Serial.println("ECG MODEL READY");

  timer = timerBegin(1000000);               // ESP32 core 3.x API; for core 2.x: timerBegin(0,80,true)+timerAttachInterrupt
  timerAttachInterrupt(timer, &onTimer);
  timerAlarm(timer, 1000000 / ECG_FS, true, 0);
}

void loop() {
  if (!tick) return;
  tick = false;
  if (digitalRead(PIN_LOP) || digitalRead(PIN_LON)) { Serial.println("leads off"); return; }

  float y = biquad_bp((float)analogRead(PIN_ECG));
  int64_t n = head; sig[n & (BUF - 1)] = y; head++;
#if STREAM
  Serial.println(y);
#endif
  if (n < ECG_FS) { prev = y; return; }      // 1 s filter settling

  // detector: smoothed squared derivative with adaptive threshold
  float d = y - prev; prev = y;
  env = 0.9f * env + 0.1f * d * d;
  sigmax = max(sigmax * 0.9995f, env);
  thr = 0.25f * sigmax;

  if (env > thr && (n - last_r) > REFRACT && cand_idx < 0) {
    cand_idx = n;

#if DEBUG_RPEAK
    totalCandidates++;
    Serial.printf("[CANDIDATE] sample=%lld env=%.2f thr=%.2f\n",
                  (long long)n, env, thr);
#endif
}
  if (cand_idx >= 0 && n - cand_idx >= 0.08f * ECG_FS) {     // search R (max |y|) in last 80 ms + before
    int64_t best = cand_idx - 10; float bv = -1;
    for (int64_t i = cand_idx - 12; i <= n; i++) { float a = fabsf(S(i)); if (a > bv) { bv = a; best = i; } }
    cand_idx = -1;

    if (best - last_r > REFRACT) {

      #if DEBUG_RPEAK
    totalDetectedPeaks++;
    Serial.printf("[R-PEAK] index=%lld amplitude=%.2f count=%lu\n",
                (long long)best,
                bv,
                (unsigned long)totalDetectedPeaks);
#endif

      if (last_r > 0) {                                       // finish previous beat (post_rr now known)
        float post = (best - last_r) / (float)ECG_FS;
        pending_r = last_r;  pend_pre_rr = (last_r - prev_r) / (float)ECG_FS;
        if (prev_r < 0) pend_pre_rr = post;
        float mean = 0; for (int i = 0; i < rrh_n; i++) mean += rr_hist[i];
        pend_mean = rrh_n ? mean / rrh_n : 0.8f;
        // need ECG_POST samples after pending_r: always true (>=250ms ... check)
        if (n - pending_r >= ECG_POST) classify(pending_r, pend_pre_rr, post, pend_mean);
        if (pend_pre_rr > 0) { rr_hist[rrh_n % 8] = pend_pre_rr; if (rrh_n < 8) rrh_n++; }
      }
      prev_r = last_r; last_r = best;
    }
  }
}
