import os
os.environ['HF_HOME'] = 'D:/AI_Cache/huggingface'
import threading
import tkinter as tk
from tkinter import messagebox
import scipy.io.wavfile
from transformers import pipeline




class TextToSpeechApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Text-to-Speech")
        self.root.geometry("500x350")
        self.synthesiser = None
        self.label = tk.Label(root, text="Enter text:", font=("Arial", 12))
        self.label.pack(pady=10)
        self.text_area = tk.Text(root, height=5, width=50, font=("Arial", 10))
        self.text_area.pack(pady=5)
        self.text_area.insert("1.0", "Hello, my dog is cooler than you!")
        self.generate_btn = tk.Button(root, text="Text-to Speech", command=self.start_generation_thread,
                                      bg="#050505", fg="white", font=("Arial", 11, "bold"), height=2)
        self.generate_btn.pack(pady=20, fill='x', padx=50)
        self.status_label = tk.Label(root, text="Press button to start", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)

    def log(self, message):
        self.status_label.config(text=message)
        self.root.update_idletasks()

    def load_model(self):
        if self.synthesiser is None:
            self.log("Downloading...")
            self.synthesiser = pipeline("text-to-speech", "suno/bark")
        return self.synthesiser

    def start_generation_thread(self):
        text = self.text_area.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Err", "Enter Text!")
            return
        self.generate_btn.config(state=tk.DISABLED, text="Thinking...")
        thread = threading.Thread(target=self.generate_audio, args=(text,))
        thread.start()

    def generate_audio(self, text):
        try:
            synth = self.load_model()
            self.log("Generating audio")
            speech = synth(text, forward_params={"do_sample": True})
            output_filename = "bark_out.wav"
            scipy.io.wavfile.write(output_filename, rate=speech["sampling_rate"], data=speech["audio"].T)

            # Успех
            self.log(f"Done! Saved: {output_filename}")
            messagebox.showinfo("Done", f"File saved as:\n{output_filename}")

        except Exception as e:
            self.log("Err!")
            messagebox.showerror("Err", f"message::\n{e}")

        finally:
            self.root.after(0, lambda: self.generate_btn.config(state=tk.NORMAL, text="Generate"))


if __name__ == "__main__":
    root = tk.Tk()
    app = TextToSpeechApp(root)
    root.mainloop()