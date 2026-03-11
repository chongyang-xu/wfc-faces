"""
WFC Face Generator with Template-Guided Synthesis
Uses a hybrid approach combining structural templates with WFC texture variation.
Key improvements:
- Larger patch sizes for better coherence
- Template-guided synthesis to preserve facial structure  
- Multiple source templates for more variation
- Post-processing for smoother results
"""
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageEnhance
import random
from collections import defaultdict
import math


class TemplateGuidedWFCFaceGenerator:
    """
    WFC Face Generator that uses template guidance to maintain
    facial structure while synthesizing varied textures.
    """
    def __init__(self, patch_size=8, output_size=128):
        self.patch_size = patch_size
        self.output_size = output_size
        self.grid_size = output_size // patch_size
        self.pattern_list = None
        self.patterns = 0
        self.weights = None
        self.adj_right = None
        self.adj_below = None
        self.position_probs = None
        self.pattern_class_map = None
        self.class_patterns = defaultdict(list)
        self.template_patches = None  # Store template structure
        self.source_images = []  # Multiple source images for more patterns
        
        # Facial zone definitions (normalized)
        self.zones = {
            "hair": {"y_range": (0, 0.25), "x_range": (0.1, 0.9)},
            "hair_side_left": {"y_range": (0, 0.5), "x_range": (0, 0.15)},
            "hair_side_right": {"y_range": (0, 0.5), "x_range": (0.85, 1)},
            "forehead": {"y_range": (0.18, 0.32), "x_range": (0.25, 0.75)},
            "eyebrow_left": {"y_range": (0.30, 0.38), "x_range": (0.22, 0.44)},
            "eyebrow_right": {"y_range": (0.30, 0.38), "x_range": (0.56, 0.78)},
            "eye_left": {"y_range": (0.36, 0.48), "x_range": (0.20, 0.44)},
            "eye_right": {"y_range": (0.36, 0.48), "x_range": (0.56, 0.80)},
            "nose": {"y_range": (0.45, 0.62), "x_range": (0.40, 0.60)},
            "cheek_left": {"y_range": (0.45, 0.68), "x_range": (0.08, 0.35)},
            "cheek_right": {"y_range": (0.45, 0.68), "x_range": (0.65, 0.92)},
            "mouth": {"y_range": (0.65, 0.78), "x_range": (0.32, 0.68)},
            "chin": {"y_range": (0.78, 0.95), "x_range": (0.30, 0.70)},
            "jaw_left": {"y_range": (0.55, 0.88), "x_range": (0, 0.20)},
            "jaw_right": {"y_range": (0.55, 0.88), "x_range": (0.80, 1)},
        }

    def _patch_key(self, patch):
        return tuple(patch.flatten())

    def _key_to_patch(self, key):
        return np.array(key, dtype=np.uint8).reshape(self.patch_size, self.patch_size, 3)

    def _classify_patch(self, patch):
        """Classify patch by color and structure."""
        mean = np.mean(patch, axis=(0, 1))
        std = np.std(patch)
        brightness = np.mean(patch)
        r, g, b = mean[0], mean[1], mean[2]
        
        # Background
        if brightness < 45:
            return "background"
        
        # Hair
        if brightness < 70:
            return "hair"
        
        # Eyebrows
        if 60 <= brightness < 100 and std < 50:
            return "eyebrow"
        
        # Eyes (dark with contrast)
        if brightness < 90 and std > 35:
            return "eye"
        
        # Eye whites
        if brightness > 190 and std < 35:
            return "eye_white"
        
        # Lips
        if r > g + 40 and brightness < 150:
            return "lips"
        
        # Mouth area
        if r > g + 25 and brightness < 170:
            return "mouth"
        
        # Skin tones
        is_skin = (r > g > b) and (r > 110)
        if is_skin:
            if brightness > 185:
                return "highlight"
            if brightness > 155:
                return "skin"
            if r > g + 25:
                return "cheek"
            return "shadow"
        
        return "skin"

    def fit(self, image_paths=None, image_path=None):
        """
        Learn patterns from one or more source images.
        
        Args:
            image_paths: List of image paths to learn from
            image_path: Single image path (for backward compatibility)
        """
        if image_paths is None and image_path is not None:
            image_paths = [image_path]
        elif image_paths is None:
            raise ValueError("Must provide image path(s)")
        
        all_patches = []
        all_patch_positions = []
        all_patch_classes = []
        source_info = []  # Track which source each patch came from
        
        for src_idx, img_path in enumerate(image_paths):
            img = Image.open(img_path).convert("RGB")
            img = img.resize((self.output_size, self.output_size), Image.Resampling.LANCZOS)
            img_array = np.array(img)
            self.source_images.append(img_array)
            
            for gy in range(self.grid_size):
                for gx in range(self.grid_size):
                    y1, y2 = gy * self.patch_size, (gy + 1) * self.patch_size
                    x1, x2 = gx * self.patch_size, (gx + 1) * self.patch_size
                    patch = img_array[y1:y2, x1:x2]
                    
                    all_patches.append(patch)
                    all_patch_positions.append((gy, gx))
                    pclass = self._classify_patch(patch)
                    all_patch_classes.append(pclass)
                    source_info.append(src_idx)
        
        # Build pattern database
        pattern_counts = defaultdict(int)
        pattern_classes = defaultdict(set)
        pattern_positions = defaultdict(list)
        pattern_sources = defaultdict(set)

        for i, patch in enumerate(all_patches):
            key = self._patch_key(patch)
            pattern_counts[key] += 1
            pattern_classes[key].add(all_patch_classes[i])
            pattern_positions[key].append(all_patch_positions[i])
            pattern_sources[key].add(source_info[i])

        self.pattern_list = list(pattern_counts.keys())
        self.patterns = len(self.pattern_list)
        
        # Map patterns to classes
        self.pattern_class_map = {}
        for key in self.pattern_list:
            classes = list(pattern_classes[key])
            primary_class = classes[0] if classes else "skin"
            self.pattern_class_map[key] = primary_class
            self.class_patterns[primary_class].append(key)

        # Calculate weights
        total = sum(pattern_counts.values())
        self.weights = np.array([pattern_counts[p] / total for p in self.pattern_list], dtype=float)

        # Build position probability map
        self._build_position_probs(pattern_positions)
        
        # Build adjacency constraints
        self._build_adjacency()
        
        # Store template structure from first image
        self._store_template_structure(all_patches, all_patch_positions, all_patch_classes)
        
        print("Learned %d patterns from %d source(s), Grid: %dx%d" % (
            self.patterns, len(image_paths), self.grid_size, self.grid_size))

    def _store_template_structure(self, patches, positions, classes):
        """Store the structural template from the first source image."""
        self.template_patches = {}
        self.template_classes = {}
        
        for i, patch in enumerate(patches):
            pos = positions[i]
            # Only store if from first source
            key = self._patch_key(patch)
            if key in self.pattern_list:
                self.template_patches[pos] = key
                self.template_classes[pos] = classes[i]

    def _build_position_probs(self, pattern_positions):
        """Build position probability map with class-based constraints."""
        self.position_probs = np.ones((self.grid_size, self.grid_size, self.patterns)) * 0.01
        
        for pi, key in enumerate(self.pattern_list):
            pclass = self.pattern_class_map[key]
            orig_positions = pattern_positions[key]
            
            # Strong boost for original positions
            for (gy, gx) in orig_positions:
                self.position_probs[gy, gx, pi] *= 30.0
            
            # Symmetric boost
            for (gy, gx) in orig_positions:
                sym_x = self.grid_size - 1 - gx
                if 0 <= sym_x < self.grid_size:
                    self.position_probs[gy, sym_x, pi] *= 15.0
            
            # Class-zone matching
            for gy in range(self.grid_size):
                for gx in range(self.grid_size):
                    zone = self._get_zone(gy, gx)
                    if self._class_matches_zone(pclass, zone):
                        self.position_probs[gy, gx, pi] *= 10.0
        
        # Normalize
        for gy in range(self.grid_size):
            for gx in range(self.grid_size):
                t = self.position_probs[gy, gx].sum()
                if t > 0:
                    self.position_probs[gy, gx] /= t

    def _get_zone(self, gy, gx):
        """Get facial zone for grid position."""
        ny, nx = gy / self.grid_size, gx / self.grid_size
        for zn, zd in self.zones.items():
            if (zd["y_range"][0] <= ny < zd["y_range"][1] and 
                zd["x_range"][0] <= nx < zd["x_range"][1]):
                return zn
        return "unknown"

    def _class_matches_zone(self, pclass, zone):
        """Check if pattern class matches zone."""
        matches = {
            "hair": ["hair", "hair_side_left", "hair_side_right"],
            "eyebrow": ["eyebrow_left", "eyebrow_right"],
            "eye": ["eye_left", "eye_right"],
            "eye_white": ["eye_left", "eye_right"],
            "nose": ["nose"],
            "mouth": ["mouth"],
            "lips": ["mouth"],
            "cheek": ["cheek_left", "cheek_right"],
            "highlight": ["forehead", "nose", "chin"],
            "skin": ["forehead", "cheek_left", "cheek_right", "chin", "nose"],
            "shadow": ["jaw_left", "jaw_right", "chin"],
            "background": ["hair_side_left", "hair_side_right", "jaw_left", "jaw_right"],
        }
        return zone in matches.get(pclass, [])

    def _build_adjacency(self):
        """Build adjacency constraints."""
        self.adj_right = defaultdict(set)
        self.adj_below = defaultdict(set)
        
        for i, key1 in enumerate(self.pattern_list):
            p1 = self._key_to_patch(key1)
            for j, key2 in enumerate(self.pattern_list):
                p2 = self._key_to_patch(key2)
                
                # Edge matching with relaxed threshold for larger patches
                right_diff = np.sum((p1[:, -1, :].astype(float) - p2[:, 0, :].astype(float)) ** 2)
                if right_diff < 500:
                    self.adj_right[i].add(j)
                
                below_diff = np.sum((p1[-1, :, :].astype(float) - p2[0, :, :].astype(float)) ** 2)
                if below_diff < 500:
                    self.adj_below[i].add(j)

        # Ensure connectivity
        all_p = set(range(self.patterns))
        for i in range(self.patterns):
            if not self.adj_right[i]:
                self.adj_right[i] = all_p.copy()
            if not self.adj_below[i]:
                self.adj_below[i] = all_p.copy()
            self.adj_right[i].add(i)
            self.adj_below[i].add(i)

    def generate(self, seed=None, max_retries=100, fidelity=0.7, blend=True):
        """
        Generate a new face using template-guided WFC.
        
        Args:
            seed: Random seed
            max_retries: Maximum generation attempts
            fidelity: How closely to follow template structure (0-1)
            blend: Whether to blend patch edges for smoother results
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        if self.pattern_list is None:
            raise ValueError("Must call fit() first")

        for attempt in range(max_retries):
            try:
                result = self._generate_single(fidelity=fidelity)
                if blend:
                    result = self._blend_patches(result)
                return result
            except Exception as e:
                if attempt < max_retries - 1:
                    continue
        raise ValueError("Failed after %d attempts" % max_retries)

    def _generate_single(self, fidelity=0.7):
        """Single WFC generation with template guidance."""
        n, npatt = self.grid_size, self.patterns
        wave = np.ones((n, n, npatt), dtype=bool)
        collapsed = np.full((n, n), -1, dtype=int)
        remaining = n * n

        # Initialize with template guidance
        for gy in range(n):
            for gx in range(n):
                if self.template_patches and (gy, gx) in self.template_patches:
                    template_key = self.template_patches[(gy, gx)]
                    if template_key in self.pattern_list:
                        template_idx = self.pattern_list.index(template_key)
                        # Boost template pattern and similar patterns
                        for p in range(npatt):
                            if p == template_idx:
                                self.position_probs[gy, gx, p] *= 5
                            elif (self.pattern_class_map[self.pattern_list[p]] == 
                                  self.pattern_class_map[template_key]):
                                self.position_probs[gy, gx, p] *= 2
        
        # Apply fidelity-based constraints
        for gy in range(n):
            for gx in range(n):
                pp = self.position_probs[gy, gx]
                threshold = np.percentile(pp, (1 - fidelity) * 80)
                for p in range(npatt):
                    if pp[p] < threshold:
                        wave[gy, gx, p] = False

        while remaining > 0:
            # Find minimum entropy cell
            min_ent, min_cells = npatt + 1, []
            for y in range(n):
                for x in range(n):
                    if collapsed[y, x] >= 0:
                        continue
                    cnt = np.sum(wave[y, x])
                    if cnt == 0:
                        raise ValueError("Contradiction")
                    if cnt < min_ent:
                        min_ent, min_cells = cnt, [(y, x)]
                    elif cnt == min_ent:
                        min_cells.append((y, x))

            if not min_cells:
                break

            # Prioritize top-down
            min_cells.sort(key=lambda c: c[0] + abs(c[1] - n/2) * 0.2)
            y, x = min_cells[0]

            poss = [c for c in range(npatt) if wave[y, x, c]]

            # Neighbor constraints
            if x > 0 and collapsed[y, x-1] >= 0:
                left = collapsed[y, x-1]
                valid = self.adj_right.get(left, set(range(npatt)))
                poss = [p for p in poss if p in valid]
            
            if y > 0 and collapsed[y-1, x] >= 0:
                top = collapsed[y-1, x]
                valid = self.adj_below.get(top, set(range(npatt)))
                poss = [p for p in poss if p in valid]
            
            # Template guidance
            if self.template_patches and (y, x) in self.template_patches:
                template_key = self.template_patches[(y, x)]
                if template_key in self.pattern_list:
                    template_idx = self.pattern_list.index(template_key)
                    template_class = self.pattern_class_map[template_key]
                    
                    # Boost same-class patterns
                    class_poss = [p for p in poss 
                                  if self.pattern_class_map[self.pattern_list[p]] == template_class]
                    if class_poss and random.random() < fidelity:
                        poss = class_poss

            if not poss:
                poss = [c for c in range(npatt) if wave[y, x, c]]
            
            if not poss:
                # Fallback to template pattern
                if self.template_patches and (y, x) in self.template_patches:
                    template_key = self.template_patches[(y, x)]
                    if template_key in self.pattern_list:
                        poss = [self.pattern_list.index(template_key)]
                
                if not poss:
                    poss = [0]

            # Weighted selection
            pp = self.position_probs[y, x]
            w = self.weights[poss] * (pp[poss] + 0.01)
            if w.sum() > 0:
                w = w / w.sum()
            else:
                w = np.ones(len(poss)) / len(poss)

            collapsed[y, x] = random.choices(poss, weights=w)[0]
            remaining -= 1

        # Reconstruct
        result = np.zeros((n * self.patch_size, n * self.patch_size, 3), dtype=np.uint8)
        for y in range(n):
            for x in range(n):
                p = self._key_to_patch(self.pattern_list[collapsed[y, x]])
                result[y*self.patch_size:(y+1)*self.patch_size, 
                       x*self.patch_size:(x+1)*self.patch_size] = p
        return result

    def _blend_patches(self, image):
        """Apply light smoothing to blend patch edges."""
        img = Image.fromarray(image)
        # Very light Gaussian blur to soften patch edges
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
        # Sharpen to restore detail
        img = img.filter(ImageFilter.UnsharpMask(radius=1, percent=80, threshold=3))
        return np.array(img)

    def save_result(self, image, path):
        """Save generated image."""
        Image.fromarray(image).save(path)
        print("Saved to " + path)


def create_face_template(width=128, height=128, params=None):
    """Create a high-resolution face template."""
    if params is None:
        params = {}
    
    skin_tone = params.get('skin_tone', 'medium')
    hair_color = params.get('hair_color', 'brown')
    eye_color = params.get('eye_color', 'brown')
    expression = params.get('expression', 'neutral')
    
    face = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Color palettes
    skin_colors = {
        'light': {'base': [250, 215, 195], 'shadow': [225, 185, 170], 'highlight': [255, 235, 220]},
        'medium': {'base': [215, 170, 140], 'shadow': [185, 140, 115], 'highlight': [245, 205, 180]},
        'dark': {'base': [160, 115, 90], 'shadow': [125, 85, 68], 'highlight': [200, 155, 130]},
    }
    skin = skin_colors.get(skin_tone, skin_colors['medium'])
    
    hair_colors = {
        'blonde': [205, 175, 125],
        'brown': [95, 70, 55],
        'dark': [45, 36, 32],
        'red': [155, 85, 60],
        'black': [35, 28, 25],
    }
    hair = hair_colors.get(hair_color, hair_colors['brown'])
    
    eye_colors = {
        'blue': [110, 155, 195],
        'green': [105, 145, 95],
        'brown': [115, 85, 65],
        'dark': [65, 55, 50],
        'hazel': [140, 120, 80],
    }
    eye = eye_colors.get(eye_color, eye_colors['brown'])
    
    def dist(y, x, cy, cx):
        return math.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    
    # 1. Background
    face[:, :] = [25, 22, 28]
    
    # 2. Face shape with smooth shading
    center_y, center_x = height * 0.55, width / 2
    for y in range(height):
        for x in range(width):
            dx = (x - center_x) / (width * 0.38)
            dy = (y - center_y) / (height * 0.42)
            face_dist = math.sqrt(dx * dx + dy * dy)
            
            if face_dist < 1.0:
                shade = 1.0 - face_dist * 0.18
                vert_shade = 1.0 - (y / height) * 0.08
                
                r = int(skin['base'][0] * shade * vert_shade)
                g = int(skin['base'][1] * shade * vert_shade)
                b = int(skin['base'][2] * shade * vert_shade)
                face[y, x] = [max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))]
    
    # 3. Hair with gradient
    hair_line = int(height * 0.20)
    for y in range(hair_line + 8):
        for x in range(width):
            curve = int(5 * math.sin(x / 12))
            if y < hair_line + curve:
                noise = random.randint(-10, 10)
                # Hair gradient
                grad = 1.0 - y / hair_line * 0.3
                face[y, x] = [
                    max(0, min(255, int(hair[0] * grad + noise))),
                    max(0, min(255, int(hair[1] * grad + noise))),
                    max(0, min(255, int(hair[2] * grad + noise)))
                ]
    
    # Side hair
    side_width = min(14, width // 8)
    for y in range(int(height * 0.15), int(height * 0.55)):
        for x in range(side_width):
            if random.random() > 0.08:
                face[y, x] = hair
        for x in range(width - side_width, width):
            if random.random() > 0.08:
                face[y, x] = hair
    
    # 4. Eyebrows
    brow_y = int(height * 0.33)
    brow_color = [int(c * 0.75) for c in hair]
    
    for eye_offset in [-1, 1]:
        brow_center_x = width // 2 + eye_offset * int(width * 0.18)
        for bx in range(brow_center_x - int(width * 0.10), brow_center_x + int(width * 0.10)):
            brow_curve = int(3 * math.sin((bx - brow_center_x) / 8))
            by = brow_y + brow_curve
            for dy in range(-3, 3):
                if 0 <= by + dy < height:
                    face[by + dy, bx] = brow_color
    
    # 5. Eyes (detailed almond shape)
    eye_y = int(height * 0.40)
    left_eye_x = int(width * 0.30)
    right_eye_x = int(width * 0.70)
    
    for eye_x in [left_eye_x, right_eye_x]:
        for dy in range(-6, 6):
            for dx in range(-8, 8):
                eye_dist = abs(dx) / 7 + abs(dy) / 5
                if eye_dist < 0.95:
                    py, px = eye_y + dy, eye_x + dx
                    if 0 <= py < height and 0 <= px < width:
                        if eye_dist < 0.35:
                            face[py, px] = eye
                        elif eye_dist < 0.5:
                            face[py, px] = [40, 35, 32]
                        else:
                            # Eye white with subtle gradient
                            grad = 1.0 - eye_dist * 0.1
                            face[py, px] = [int(245 * grad), int(240 * grad), int(235 * grad)]
        
        # Eye outline
        for dx in range(-8, 9):
            ey_top = eye_y - 5 + int(2 * math.cos(dx / 3))
            ey_bot = eye_y + 5 - int(2 * math.cos(dx / 3))
            if 0 <= ey_top < height:
                face[ey_top, eye_x + dx] = [80, 65, 55]
            if 0 <= ey_bot < height:
                face[ey_bot, eye_x + dx] = [80, 65, 55]
    
    # 6. Nose with shading
    nose_top = int(height * 0.46)
    nose_bot = int(height * 0.64)
    
    for y in range(nose_top, nose_bot):
        nw = max(3, int(7 - (y - nose_top) / 4))
        for x in range(width // 2 - nw, width // 2 + nw + 1):
            if 0 <= y < height and 0 <= x < width:
                shade = 0.85 - abs(x - width // 2) / nw * 0.15
                face[y, x] = [int(c * shade) for c in skin['base']]
    
    # Nose highlight
    for dy in range(-3, 3):
        for dx in range(-3, 3):
            ty, tx = int(height * 0.62) + dy, width // 2 + dx
            if 0 <= ty < height and 0 <= tx < width:
                face[ty, tx] = [min(255, c + 25) for c in face[ty, tx]]
    
    # 7. Mouth with expression
    mouth_y = int(height * 0.72)
    mouth_w = int(width * 0.17)
    
    if expression == 'smile':
        mouth_curve = -6
    elif expression == 'frown':
        mouth_curve = 6
    else:
        mouth_curve = -2
    
    for x in range(width // 2 - mouth_w, width // 2 + mouth_w):
        curve_offset = int(mouth_curve * (1 - ((x - width // 2) / mouth_w) ** 2))
        my = mouth_y + curve_offset
        
        for dy in range(-4, 4):
            if 0 <= my + dy < height:
                if dy == 0:
                    face[my, x] = [165, 60, 60]
                elif abs(dy) <= 2:
                    face[my + dy, x] = [195, 80, 80]
    
    # 8. Cheek blush
    for cheek_offset in [-1, 1]:
        cheek_x = width // 2 + cheek_offset * int(width * 0.22)
        cheek_y = int(height * 0.55)
        for dy in range(-9, 9):
            for dx in range(-9, 9):
                d = dist(cheek_y + dy, cheek_x + dx, cheek_y, cheek_x)
                if d < 11:
                    py, px = cheek_y + dy, cheek_x + dx
                    if 0 <= py < height and 0 <= px < width:
                        blush = int(30 * (1 - d / 11))
                        face[py, px] = [
                            min(255, face[py, px, 0] + blush),
                            face[py, px, 1],
                            min(255, face[py, px, 2] + blush // 2)
                        ]
    
    return face


def main():
    print("=" * 60)
    print("Template-Guided WFC Face Generator")
    print("=" * 60)
    
    # Create diverse high-res templates
    print("\n[1] Creating face templates...")
    
    templates = [
        create_face_template(width=128, height=128, params={
            'skin_tone': 'medium', 'hair_color': 'brown', 
            'eye_color': 'brown', 'expression': 'smile'
        }),
        create_face_template(width=128, height=128, params={
            'skin_tone': 'light', 'hair_color': 'blonde', 
            'eye_color': 'blue', 'expression': 'smile'
        }),
        create_face_template(width=128, height=128, params={
            'skin_tone': 'dark', 'hair_color': 'black', 
            'eye_color': 'dark', 'expression': 'neutral'
        }),
        create_face_template(width=128, height=128, params={
            'skin_tone': 'medium', 'hair_color': 'red', 
            'eye_color': 'green', 'expression': 'smile'
        }),
    ]
    
    for i, t in enumerate(templates):
        Image.fromarray(t).save(f"templates/template_{i}.png")
    
    # Save primary
    Image.fromarray(templates[0]).save("synthetic_face_input.png")
    print("    Created %d templates" % len(templates))
    
    # Train WFC on multiple templates for more variety
    print("\n[2] Training WFC model on all templates...")
    gen = TemplateGuidedWFCFaceGenerator(patch_size=8, output_size=128)

    # Fit on all templates
    template_paths = [f"templates/template_{i}.png" for i in range(len(templates))]
    gen.fit(image_paths=template_paths)
    
    # Generate variations
    print("\n[3] Generating face variations...")
    generated = []
    
    # High fidelity (similar to template) - these should be most coherent
    for i in range(8):
        g = gen.generate(seed=i * 137 + 42, fidelity=0.80, blend=True)
        generated.append(g)
        gen.save_result(g, f"output/generated_face_{i}.png")
    
    # Medium fidelity (more variation)
    for i in range(8, 12):
        g = gen.generate(seed=i * 137 + 42, fidelity=0.65, blend=True)
        generated.append(g)
        gen.save_result(g, f"output/generated_face_{i}.png")
    
    # Create comparison
    print("\n[4] Creating comparison image...")
    comp = Image.new("RGB", (640, 512))
    
    # Original (scaled)
    orig = Image.fromarray(templates[0]).resize((128, 128), Image.Resampling.LANCZOS)
    comp.paste(orig, (0, 0))
    
    # Generated
    for i, g in enumerate(generated):
        row = i // 5
        col = i % 5
        gen_img = Image.fromarray(g).resize((128, 128), Image.Resampling.LANCZOS)
        comp.paste(gen_img, (col * 128, 128 + row * 128))
    
    comp.save("output/comparison.png")
    print("    Saved: output/comparison.png")
    
    # Create grid
    print("\n[5] Creating face grid...")
    grid_cols = 4
    grid_rows = (len(generated) + grid_cols - 1) // grid_cols
    grid_img = Image.new("RGB", (192 * grid_cols, 192 * grid_rows))
    
    for i, g in enumerate(generated):
        row = i // grid_cols
        col = i % grid_cols
        gen_img = Image.fromarray(g).resize((192, 192), Image.Resampling.LANCZOS)
        grid_img.paste(gen_img, (col * 192, row * 192))
    
    grid_img.save("output/face_grid.png")
    print("    Saved: output/face_grid.png")
    
    # Also create an upscaled version of the best faces
    print("\n[6] Creating upscaled showcase...")
    showcase_cols = 4
    showcase_rows = 2
    showcase_img = Image.new("RGB", (256 * showcase_cols, 256 * showcase_rows))
    
    for i, g in enumerate(generated[:8]):  # Best 8 faces
        row = i // showcase_cols
        col = i % showcase_cols
        gen_img = Image.fromarray(g).resize((256, 256), Image.Resampling.LANCZOS)
        # Add slight contrast enhancement
        enhancer = ImageEnhance.Contrast(gen_img)
        gen_img = enhancer.enhance(1.1)
        showcase_img.paste(gen_img, (col * 256, row * 256))
    
    showcase_img.save("output/showcase.png")
    print("    Saved: output/showcase.png")
    
    print("\n" + "=" * 60)
    print("Generation complete!")
    print("=" * 60)
    print("\nOutput files:")
    print("  - synthetic_face_input.png: Primary training template")
    print("  - templates/template_*.png: Additional training templates")
    print("  - output/generated_face_*.png: Generated variations (12 total)")
    print("  - output/comparison.png: Original + generated comparison")
    print("  - output/face_grid.png: Grid of all generated faces")
    print("  - output/showcase.png: Upscaled showcase of best faces")


if __name__ == "__main__":
    main()
