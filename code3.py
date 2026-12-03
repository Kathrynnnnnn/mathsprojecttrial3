
import tkinter as tk
from tkinter import messagebox
import numpy as np
import sounddevice as sd
import threading

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ==========================================
# SONORA - MATHEMATICS OF SOUND
# ==========================================

SAMPLE_RATE = 44100

recording_data = []
recording_lock = threading.Lock()

stream = None
is_recording = False
audio_data = None


# ==========================================
# MAIN WINDOW
# ==========================================

root = tk.Tk()
root.title("SONORA | Mathematics of Sound")
root.geometry("1150x850")
root.configure(bg="white")
root.minsize(950, 700)


# ==========================================
# HEADER
# ==========================================

header = tk.Frame(root, bg="white")
header.pack(fill="x", pady=15)

title = tk.Label(
    header,
    text="SONORA",
    font=("Arial", 30, "bold"),
    bg="white",
    fg="#202020"
)
title.pack()

subtitle = tk.Label(
    header,
    text="MATHEMATICS OF SOUND",
    font=("Arial", 11),
    bg="white",
    fg="#777777"
)
subtitle.pack(pady=3)


# ==========================================
# STATUS
# ==========================================

status_label = tk.Label(
    root,
    text="READY TO RECORD",
    font=("Arial", 11, "bold"),
    bg="white",
    fg="#555555"
)
status_label.pack(pady=5)


# ==========================================
# RECORDING FUNCTIONS
# ==========================================

def audio_callback(indata, frames, time, status):

    if status:
        print(status)

    with recording_lock:
        recording_data.append(indata[:, 0].copy())


def start_recording():

    global stream, is_recording, audio_data

    if is_recording:
        return

    sd.stop()

    with recording_lock:
        recording_data.clear()

    audio_data = None
    is_recording = True

    try:

        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=audio_callback
        )

        stream.start()

        status_label.config(
            text="● RECORDING...",
            fg="#E53935"
        )

    except Exception as e:

        is_recording = False

        messagebox.showerror(
            "Microphone Error",
            str(e)
        )


def stop_recording():

    global stream, is_recording, audio_data

    if not is_recording:
        return

    is_recording = False

    try:

        stream.stop()
        stream.close()
        stream = None

        with recording_lock:

            if recording_data:
                audio_data = np.concatenate(recording_data)

        if audio_data is None or len(audio_data) == 0:

            status_label.config(
                text="NO AUDIO RECORDED",
                fg="#E53935"
            )

        else:

            status_label.config(
                text="RECORDING SAVED",
                fg="#219653"
            )

    except Exception as e:

        messagebox.showerror(
            "Recording Error",
            str(e)
        )


# ==========================================
# PLAYBACK FUNCTIONS
# ==========================================

def play_recording():

    if audio_data is None or len(audio_data) == 0:

        messagebox.showwarning(
            "No Recording",
            "Record something first!"
        )
        return

    if is_recording:
        messagebox.showwarning(
            "Recording Active",
            "Stop recording before playback."
        )
        return

    def playback():

        try:

            status_label.config(
                text="PLAYING RECORDING...",
                fg="#2878D0"
            )

            sd.play(audio_data, SAMPLE_RATE)
            sd.wait()

            root.after(
                0,
                lambda: status_label.config(
                    text="PLAYBACK COMPLETE",
                    fg="#219653"
                )
            )

        except Exception as e:

            root.after(
                0,
                lambda: messagebox.showerror(
                    "Playback Error", str(e)
                )
            )

    threading.Thread(
        target=playback,
        daemon=True
    ).start()


def stop_playback():

    sd.stop()

    status_label.config(
        text="PLAYBACK STOPPED",
        fg="#555555"
    )


# ==========================================
# DELETE RECORDING
# ==========================================

def delete_recording():

    global audio_data

    if is_recording:
        stop_recording()

    sd.stop()

    audio_data = None

    with recording_lock:
        recording_data.clear()

    status_label.config(
        text="RECORDING DELETED - READY AGAIN",
        fg="#E53935"
    )

    clear_graphs()


# ==========================================
# MATHEMATICAL WAVE ANALYSIS
# ==========================================

def analyze_audio():

    if is_recording:
        messagebox.showwarning(
            "Recording Active",
            "Stop recording before analyzing."
        )
        return

    if audio_data is None or len(audio_data) < 1000:

        messagebox.showwarning(
            "Insufficient Audio",
            "Please record some audio first."
        )
        return

    status_label.config(
        text="ANALYZING AUDIO...",
        fg="#2878D0"
    )

    # Remove DC offset
    signal = audio_data.astype(np.float64)
    signal = signal - np.mean(signal)

    # Time axis
    duration = len(signal) / SAMPLE_RATE

    t = np.arange(len(signal)) / SAMPLE_RATE

    # ======================================
    # FIND DOMINANT FREQUENCY
    # ======================================

    fft_values = np.fft.rfft(signal)
    frequencies = np.fft.rfftfreq(
        len(signal), 1 / SAMPLE_RATE
    )

    magnitudes = np.abs(fft_values)

    # Ignore frequencies outside voice-analysis range
    valid = (
        (frequencies >= 70) &
        (frequencies <= 1000)
    )

    if not np.any(valid):

        messagebox.showwarning(
            "Analysis Error",
            "Could not identify a dominant frequency."
        )
        return

    valid_indices = np.where(valid)[0]

    peak_index = valid_indices[
        np.argmax(magnitudes[valid])
    ]

    dominant_frequency = frequencies[peak_index]

    # ======================================
    # GENERATE MATHEMATICAL MODELS
    # ======================================

    angle = 2 * np.pi * dominant_frequency * t

    sine_wave = np.sin(angle)

    cosine_wave = np.cos(angle)

    # Tangent has vertical asymptotes.
    # Clip its values to keep the model finite.
    tangent_wave = np.clip(
        np.tan(angle),
        -5,
        5
    )

    # ======================================
    # FIT MODELS TO ORIGINAL AUDIO
    # ======================================

    def fit_model(wave):

        matrix = np.column_stack([
            wave,
            np.ones(len(wave))
        ])

        coefficients, _, _, _ = np.linalg.lstsq(
            matrix,
            signal,
            rcond=None
        )

        fitted = matrix @ coefficients

        return fitted

    fitted_sine = fit_model(sine_wave)
    fitted_cosine = fit_model(cosine_wave)
    fitted_tangent = fit_model(tangent_wave)

    # ======================================
    # CALCULATE MODEL ACCURACY
    # ======================================

    def calculate_accuracy(fitted):

        total_error = np.sum(
            (signal - fitted) ** 2
        )

        total_variance = np.sum(
            (signal - np.mean(signal)) ** 2
        )

        if total_variance == 0:
            return 0

        r_squared = 1 - (
            total_error / total_variance
        )

        return max(0, r_squared * 100)

    sine_accuracy = calculate_accuracy(fitted_sine)
    cosine_accuracy = calculate_accuracy(fitted_cosine)
    tangent_accuracy = calculate_accuracy(fitted_tangent)

    # ======================================
    # PLOT WAVEFORMS
    # ======================================

    ax1.clear()
    ax2.clear()

    # Display first 0.08 seconds
    display_length = min(
        len(signal),
        int(SAMPLE_RATE * 0.08)
    )

    # Reduce graph points for smooth rendering
    step = max(1, display_length // 5000)

    indices = np.arange(
        0,
        display_length,
        step
    )

    ax1.plot(
        t[indices],
        signal[indices],
        color="white",
        linewidth=1.1,
        label="Original Audio"
    )

    ax1.plot(
        t[indices],
        fitted_sine[indices],
        color="red",
        linewidth=1.5,
        label="Sine"
    )

    ax1.plot(
        t[indices],
        fitted_cosine[indices],
        color="#318CE7",
        linewidth=1.5,
        label="Cosine"
    )

    ax1.plot(
        t[indices],
        fitted_tangent[indices],
        color="#39D353",
        linewidth=1.3,
        label="Tangent"
    )

    ax1.set_title(
        "MATHEMATICAL WAVE COMPARISON",
        color="white",
        fontsize=12
    )

    ax1.set_xlabel("Time (seconds)", color="white")
    ax1.set_ylabel("Amplitude", color="white")

    ax1.legend(
        facecolor="#222222",
        labelcolor="white"
    )

    ax1.grid(
        True,
        color="#444444",
        alpha=0.5
    )

    # ======================================
    # FREQUENCY SPECTRUM
    # ======================================

    ax2.plot(
        frequencies,
        magnitudes,
        color="#F5C542",
        linewidth=1
    )

    ax2.axvline(
        dominant_frequency,
        color="red",
        linestyle="--",
        label=f"Dominant: {dominant_frequency:.2f} Hz"
    )

    ax2.set_title(
        "FREQUENCY SPECTRUM (FFT)",
        color="white",
        fontsize=12
    )

    ax2.set_xlabel("Frequency (Hz)", color="white")
    ax2.set_ylabel("Magnitude", color="white")

    ax2.set_xlim(0, 2000)

    ax2.legend(
        facecolor="#222222",
        labelcolor="white"
    )

    ax2.grid(
        True,
        color="#444444",
        alpha=0.5
    )

    for ax in [ax1, ax2]:

        ax.set_facecolor("black")

        ax.tick_params(
            colors="white"
        )

        for spine in ax.spines.values():
            spine.set_color("#777777")

    figure.tight_layout()

    canvas.draw()

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    results_label.config(
        text=(
            f"Duration: {duration:.2f} seconds     "
            f"Dominant Frequency: {dominant_frequency:.2f} Hz\n\n"
            f"SINE MODEL: {sine_accuracy:.2f}%       "
            f"COSINE MODEL: {cosine_accuracy:.2f}%       "
            f"TANGENT MODEL: {tangent_accuracy:.2f}%"
        )
    )

    status_label.config(
        text="ANALYSIS COMPLETE",
        fg="#219653"
    )


# ==========================================
# CLEAR GRAPHS
# ==========================================

def clear_graphs():

    ax1.clear()
    ax2.clear()

    for ax in [ax1, ax2]:

        ax.set_facecolor("black")
        ax.tick_params(colors="white")

        for spine in ax.spines.values():
            spine.set_color("#777777")

    ax1.set_title(
        "WAVEFORM WILL APPEAR HERE",
        color="white"
    )

    ax2.set_title(
        "FREQUENCY SPECTRUM",
        color="white"
    )

    canvas.draw()

    results_label.config(
        text="No analysis available."
    )


# ==========================================
# BUTTONS
# ==========================================

button_frame = tk.Frame(
    root,
    bg="white"
)

button_frame.pack(pady=12)


def create_button(text, command, color):

    return tk.Button(
        button_frame,
        text=text,
        command=command,
        font=("Arial", 10, "bold"),
        bg=color,
        fg="white",
        activebackground="#333333",
        activeforeground="white",
        relief="flat",
        padx=15,
        pady=12,
        cursor="hand2"
    )


create_button(
    "● START RECORDING",
    start_recording,
    "#E53935"
).grid(row=0, column=0, padx=5, pady=5)

create_button(
    "■ STOP RECORDING",
    stop_recording,
    "#444444"
).grid(row=0, column=1, padx=5, pady=5)

create_button(
    "▶ PLAY RECORDING",
    play_recording,
    "#2878D0"
).grid(row=0, column=2, padx=5, pady=5)

create_button(
    "■ STOP PLAYBACK",
    stop_playback,
    "#666666"
).grid(row=0, column=3, padx=5, pady=5)

create_button(
    "ANALYZE WAVES",
    analyze_audio,
    "#219653"
).grid(row=1, column=0, padx=5, pady=5)

create_button(
    "DELETE RECORDING",
    delete_recording,
    "#8E44AD"
).grid(row=1, column=1, padx=5, pady=5)


# ==========================================
# GRAPH AREA
# ==========================================

figure = Figure(
    figsize=(10, 5.5),
    dpi=100,
    facecolor="black"
)

ax1 = figure.add_subplot(211)
ax2 = figure.add_subplot(212)

for ax in [ax1, ax2]:

    ax.set_facecolor("black")
    ax.tick_params(colors="white")

    for spine in ax.spines.values():
        spine.set_color("#777777")

ax1.set_title(
    "WAVEFORM WILL APPEAR HERE",
    color="white"
)

ax2.set_title(
    "FREQUENCY SPECTRUM",
    color="white"
)

figure.tight_layout()

canvas = FigureCanvasTkAgg(
    figure,
    master=root
)

canvas.get_tk_widget().pack(
    fill="both",
    expand=True,
    padx=20,
    pady=10
)


# ==========================================
# ANALYSIS RESULTS
# ==========================================

results_label = tk.Label(
    root,
    text="No analysis available.",
    font=("Arial", 11, "bold"),
    bg="white",
    fg="#333333",
    justify="center"
)

results_label.pack(pady=12)


# ==========================================
# FOOTER
# ==========================================

footer = tk.Label(
    root,
    text="SONORA | Exploring the Mathematics Behind Every Sound",
    font=("Arial", 9),
    bg="white",
    fg="#999999"
)

footer.pack(pady=8)


# ==========================================
# CLOSE APPLICATION SAFELY
# ==========================================

def close_application():

    global is_recording

    if is_recording:
        stop_recording()

    sd.stop()
    root.destroy()


root.protocol(
    "WM_DELETE_WINDOW",
    close_application
)

root.mainloop()
