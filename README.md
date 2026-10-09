# 🎨 ChromaSight AI

### High-Fidelity Foveated Cognitive Assistive Engine

**Making visual information more accessible through intelligent image processing.**

ChromaSight AI is an assistive computer vision project designed to help people with color vision deficiency better distinguish visually confusing colors. By combining color vision simulation, confusion-region detection, and texture-based visual cues, the system transforms visual information into more distinguishable representations without relying on color alone.

The project explores how classical image processing and real-time visual enhancement can work together to improve accessibility.

## ✨ Key Features

* **Color Vision Deficiency Simulation** — Simulates deuteranopia to help visualize how images may appear to people with red-green color vision deficiency.
* **Confusion Region Detection** — Identifies regions where colors may be difficult to distinguish using color-space analysis.
* **Texture-Based Enhancement** — Applies patterns such as dots, hatching, and grids to visually differentiate confusing regions.
* **Real-Time Webcam Processing** — Supports visual assistance for live camera input.
* **Foveated Visual Assistance** — Explores localized enhancement around the viewer's focus area.
* **Contrast Enhancement** — Uses adaptive image enhancement techniques to improve visual clarity.
* **Temporal Stabilization** — Applies smoothing techniques to reduce distracting fluctuations in detected regions during live processing.
* **Interactive Interface** — Provides an accessible way to experiment with image enhancement and compare visual outputs.

## 🧠 How It Works

The processing pipeline combines several computer vision techniques:

1. **Input Acquisition** — Accepts static images or webcam frames.
2. **Color Simulation** — Generates a deuteranopia simulation using a color transformation matrix.
3. **Color Analysis** — Analyzes color information in perceptually relevant color spaces to identify potentially confusing regions.
4. **Mask Generation** — Produces a mask representing regions selected for enhancement.
5. **Texture Overlay** — Applies distinct visual patterns to help separate regions that might otherwise look similar.
6. **Visual Enhancement** — Improves contrast and applies localized enhancements where appropriate.
7. **Temporal Smoothing** — Stabilizes successive masks to make real-time output less visually distracting.

## 🛠️ Tech Stack

| Technology                       | Purpose                                        |
| -------------------------------- | ---------------------------------------------- |
| Python                           | Core implementation                            |
| OpenCV                           | Image processing and real-time computer vision |
| NumPy                            | Numerical operations and image transformations |
| Gradio                           | Interactive application interface              |
| LAB Color Space                  | Color analysis and region detection            |
| CLAHE                            | Local contrast enhancement                     |
| Exponential Moving Average (EMA) | Temporal smoothing                             |

## 🔬 Computer Vision Techniques

* Color transformation matrices for color vision deficiency simulation.
* LAB color-space analysis for color-based region segmentation.
* Mask generation and threshold-based processing.
* Texture synthesis and alpha blending.
* Contrast Limited Adaptive Histogram Equalization (CLAHE).
* Temporal mask stabilization for video streams.
* Localized, foveated enhancement.

## 🚀 Getting Started

### Prerequisites

* Python 3.10 or a compatible Python version.
* Git.
* A webcam for live processing (optional).

### Installation

Clone the repository:

```bash
git clone https://github.com/maram-elaian/ChromaSight-AI.git
cd ChromaSight-AI
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Run the Application

Run the project's Gradio entry-point script:

```bash
python app.py
```

> **Note:** Replace `app.py` with the actual entry-point filename if your repository uses a different name. The installation and execution commands assume that the repository includes a `requirements.txt` file.

## 🎯 Project Goals

* Explore practical applications of computer vision for accessibility.
* Improve the distinguishability of visually confusing regions.
* Combine color transformations with non-color visual cues.
* Investigate real-time image processing and localized visual enhancement.
* Demonstrate how classical computer vision techniques can address a real-world accessibility challenge.

## 🔮 Future Improvements

* Extend support to additional types of color vision deficiency.
* Improve adaptive pattern selection based on local image characteristics.
* Optimize processing performance for real-time video.
* Add quantitative evaluation of region distinguishability.
* Conduct usability testing with people who have color vision deficiency.

## 👩‍💻 Programmers 

**Maram Ashraf**  
**Haton Jehad**

Artificial Intelligence Student | Computer Vision & AI

* GitHub: [@maram-elaian](https://github.com/maram-elaian)
* Project Repository: [ChromaSight-AI](https://github.com/maram-elaian/ChromaSight-AI)

---

*Accessibility is not just about seeing more — it's about making information easier to distinguish.*

