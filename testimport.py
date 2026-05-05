import cv2
import tkinter as tk
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pyttsx3
from deep_translator import GoogleTranslator
from gtts import gTTS
import pygame

print("✓ cv2 version:", cv2.__version__)
print("✓ numpy version:", np.__version__)
try:
    print("✓ tensorflow version:", tf.__version__)
except AttributeError:
    print("✓ tensorflow imported (version check skipped)")
print("✓ mediapipe imported")
print("✓ All libraries ready!")