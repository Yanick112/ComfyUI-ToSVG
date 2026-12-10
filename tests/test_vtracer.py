import sys
import types
import unittest
import xml.etree.ElementTree as ET
from importlib import import_module
from importlib.metadata import version
import numpy as np
import pymupdf
import torch

def _install_comfy_stubs():
    nodes = types.ModuleType("nodes")
    nodes.SaveImage = type("SaveImage", (), {})
    sys.modules["nodes"] = nodes

    comfy_extras = types.ModuleType("comfy_extras")
    images = types.ModuleType("comfy_extras.nodes_images")
    images.SVG = type("SVG", (), {})
    comfy_extras.nodes_images = images
    sys.modules["comfy_extras"] = comfy_extras
    sys.modules["comfy_extras.nodes_images"] = images
    sys.modules["folder_paths"] = types.ModuleType("folder_paths")

VTRACER_VERSION = version("vtracer")
SVG_NAMESPACE = "http://www.w3.org/2000/svg"

_BLACK = (0, 0, 0)
_RED = (255, 0, 0)
_GREEN = (0, 255, 0)
_BLUE = (0, 0, 255)
_YELLOW = (255, 255, 0)
_WHITE = (255, 255, 255)

def _square_on_white(color):
    return (
        (_WHITE, _WHITE, _WHITE, _WHITE),
        (_WHITE, color, color, _WHITE),
        (_WHITE, color, color, _WHITE),
        (_WHITE, _WHITE, _WHITE, _WHITE),
    )

COLOR_GRID = (
    (_RED, _BLUE),
    (_YELLOW, _GREEN),
)
RED_SQUARE = _square_on_white(_RED)
BLACK_SQUARE = _square_on_white(_BLACK)

class VtracerRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _install_comfy_stubs()
        cls.svgnode = import_module("svgnode")

    def assert_svg_renders_as(self, node, input_pixels, expected_pixels):
        image = torch.tensor(input_pixels, dtype=torch.float32).unsqueeze(0) / 255
        options = {
            name: spec[1]["default"]
            for name, spec in node.INPUT_TYPES()["required"].items()
            if name != "image"
        }
        options.update(mode="none", filter_speckle=0)
        svg_strings, = node().convert_to_svg(image, **options)
        self.assertEqual(len(svg_strings), 1)
        svg = svg_strings[0]

        root = ET.fromstring(svg)
        self.assertEqual(root.tag, f"{{{SVG_NAMESPACE}}}svg")
        self.assertIsNotNone(root.find(f".//{{{SVG_NAMESPACE}}}path"), "Expected a traced SVG path")

        with pymupdf.open(stream=svg.encode("utf-8"), filetype="svg") as document:
            pixmap = document[0].get_pixmap(colorspace=pymupdf.csRGB, alpha=False)
        actual_pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
            pixmap.height, pixmap.width, pixmap.n
        )
        np.testing.assert_array_equal(actual_pixels, expected_pixels)

    def test_color_pixel_mode(self):
        self.assert_svg_renders_as(self.svgnode.TS_ImageToSVGStringColor_Vtracer, COLOR_GRID, COLOR_GRID)

    @unittest.skipIf(
        VTRACER_VERSION.startswith("0.6."),
        "VTracer 0.6 checks only red channel, so red on white is invisible for 0.6",
    )
    def test_bw_red_square_on_white(self):
        self.assert_svg_renders_as(self.svgnode.TS_ImageToSVGStringBW_Vtracer, RED_SQUARE, BLACK_SQUARE)
