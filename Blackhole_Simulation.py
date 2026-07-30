#NOTE: This script was made by Nasser ALHABSI | DO NOT COPY AND GET CREDITS FOR MY SCRIPT
#NOTE: Gmail: nasserhabsssiii@gmail.com | Github: Nsr-Alhabsi
#NOTE: This is a control panel for my future programmers or anyone just looking around to mess with some numbers
import pygame
import math
import copy
import customtkinter as ctk
import numpy as np
np.set_printoptions(suppress=True, precision=4)

from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GL.shaders import compileProgram, compileShader

AppSettings = {
  "Display_Settings": {
    "Set_Screen_Size": False,
    "Screen_Size": (512, 512),
    "Color_Accuracy": 34,
    "Prioritize_Quality": True,
    "FPS": 60
  },
  "Camera_Settings": {
    "Enable_Camera_Movement": True,
    "Camera_Speed": 0.3,
    "Center_Focused": True,
    "Camera_Rotation_Sensitivity": 0.15,
    "Movement_KeyBinds": [
      "W",
      "S",
      "A",
      "D",
      ],
    "Camera_FOV": 45,
    "Camera_Offset": [0.0, 15.0, 15.0],
    "Camera_Pinch_Zoom_Sensitivity": 200,
  },
  "BlackHole_Settings": {
    "BlackHole_Mass": 100_000_000 * 1.989e30,
    "BlackHole_Position": [0, 0, 0],
    "BlackHole_Radius": 3,
    "BlackHole_Detail": 64,
    "LightBeam_Count": math.sqrt(1000),
    "Rings": {
      "Particle_Distribution": 0.2,
      "Particle_Size": 2.5,
      "Particle_Amount": 180000,
      "Ring_Size": 10,
      "BlackHole_RingRotationOffset": 10,
    },
  },
  "SpaceTime_Settings": {
    "Enable_SpaceTime": True,
    "SpaceTime_Spacing": 1,
    "SpaceTime_Size": 20,
    "SpaceTime_Y_Base": -10,
    "SpaceTime_Color": [0.3, 0.3, 0.3],
    "Color_Alpha": 0.3,
    "Line_Width": 2,
    "Resolution": 1,
    "Curvature_Strength": 30.0,
    "Smoothing_Factor": 1,
    "Show_Horizon_Limit": False
  },
  "Starfield_Settings": {
    "Enable_Starfield": True,
    "Star_Count": 6000,
    "Star_Radius": 900.0,
    "Min_Brightness": 0.25,
    "Max_Brightness": 1.0,
    "Min_Point_Size": 1.0,
    "Max_Point_Size": 3.0,
  },
  "Lensing_Settings": {
    "Enable_Lensing": True,
    # Dimensionless multiplier - the shader scales this by the black hole's
    # event-horizon radius (CalculateUnitDist-derived, in scene units) each
    # frame so the visual bend strength stays proportional to the hole's
    # actual configured Radius rather than being an arbitrary constant. Note:
    # this tracks the Radius slider only, not Mass - see CalculateUnitDist's
    # docstring for why the Mass slider doesn't change the horizon's size.
    # 1.0 is calibrated to match real Schwarzschild deflection (worked out
    # by hand via the impulse approximation: this shader's inverse-square
    # accel of magnitude Bend_Strength*Rs/r^2 integrates to a total bend
    # angle of 2*Bend_Strength*Rs/b, and real deflection is 2*Rs/b - so
    # Bend_Strength=1.0 is the physically-matched value; higher exaggerates
    # the effect for visual punch, lower is subtler. Raised to 3.0 by
    # request - now that the bending zone (influenceRadius) is tightened
    # close to the horizon, the physically-accurate strength within that
    # thin shell read as barely-there; exaggerating the bend itself (rather
    # than widening the zone again, which previously caused the glow to
    # spread too far out) keeps the effect visually obvious while staying
    # close to the hole.
    "Bend_Strength": 3.0,
    "Ray_March_Steps": 96,
    # How far (scene units) an unbent ray must travel before it's considered
    # "escaped" and gets shaded with the procedural starfield instead of
    # being marched further - matches Starfield_Settings' Star_Radius.
    "Max_Distance": 900.0,
    # Multiplier on the shader's lensed-disk alpha ramp. The CPU particle
    # disk looks bright because ~100k additively-blended particles stack up
    # per pixel; the shader draws a single sampled crossing per pixel, so
    # the same per-particle alpha (~0.15 peak) used unscaled is nearly
    # invisible against the starfield - this is what makes the lensed image
    # actually visible rather than being dominated by the un-lensed CPU
    # cloud. ~4.0 gives a peak opacity around 0.6 at the disk's inner edge.
    "Disk_Lensing_Opacity": 4.0,
  }
}

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue") 

class BlackHoleControls:
  def __init__(self):
    self.default_settings = copy.deepcopy(AppSettings)
    self.ui_elements = []
    self.root = ctk.CTk()
    self.root.title("Black Hole Controller | لوحة التحكم")
    self.root.geometry("450x950")
    self.root.attributes('-topmost', True)
    self.header_frame = ctk.CTkFrame(self.root, fg_color="transparent")
    self.header_frame.pack(side="top", fill="x", pady=(10, 0), padx=10)
    self.reset_btn = ctk.CTkButton(self.header_frame, text="RESET TO DEFAULT | إعادة ضبط",
          fg_color="#E63946", hover_color="#A32630", height=40, font=("Segoe UI", 13, "bold"),
          command=self.reset_all)
    self.reset_btn.pack(fill="x")
    self.main_frame = ctk.CTkScrollableFrame(self.root, width=430)
    self.main_frame.pack(pady=10, padx=10, fill="both", expand=True)
    self.create_widgets()

  def reset_all(self):
    """Returns all live settings to their starting values and updates UI."""
    def recursive_update(target, source):
      for k, v in source.items():
        if isinstance(v, dict):
          recursive_update(target[k], v)
        else:
          target[k] = v
    
    recursive_update(AppSettings, self.default_settings)

    for widget, key, dict_ref, widget_type, val_label, is_mass in self.ui_elements:
      new_val = dict_ref[key]
      if widget_type == "slider":
        if is_mass:
          slider_pos = new_val / float(100_000_000 * 1e30)
          widget.set(slider_pos)
          val_label.configure(text=f"{slider_pos:.2f} x 10^30")
        else:
          widget.set(new_val)
          val_label.configure(text=f"{new_val:.2f}" if isinstance(new_val, float) else str(new_val))
      elif widget_type == "switch":
        if new_val: widget.select()
        else: widget.deselect()

  def create_section_header(self, en_text, ar_text):
    header_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
    header_frame.pack(fill="x", pady=(20, 10))
    
    ctk.CTkLabel(header_frame, text=en_text, font=("Segoe UI", 16, "bold"), text_color="#00ADB5").pack(side="left", padx=10)
    ctk.CTkLabel(header_frame, text=ar_text, font=("Arial", 16, "bold"), text_color="#00ADB5").pack(side="right", padx=10)

  def create_slider(self, label_en, label_ar, dict_ref, key, min_val, max_val, is_mass=False, is_int=False):
    frame = ctk.CTkFrame(self.main_frame, fg_color="#1E1E1E", corner_radius=10)
    frame.pack(fill="x", pady=5, padx=5)

    lbl_en = ctk.CTkLabel(frame, text=label_en, font=("Segoe UI", 12))
    lbl_en.pack(side="top", anchor="nw", padx=15, pady=(5, 0))
    
    lbl_ar = ctk.CTkLabel(frame, text=label_ar, font=("Arial", 12))
    lbl_ar.place(relx=1.0, x=-15, y=5, anchor="ne")

    val_label = ctk.CTkLabel(frame, text="", font=("Consolas", 12), text_color="#F8F8F2")
    val_label.pack(side="top", pady=2)

    def update_val(val):
      v = float(val)
      if is_mass:
        dict_ref[key] = float(100_000_000 * (v * 1e30))
        val_label.configure(text=f"{v:.2f} x 10^30")
      elif is_int:
        dict_ref[key] = int(v)
        val_label.configure(text=str(int(v)))
      else:
        dict_ref[key] = round(v, 2)
        val_label.configure(text=f"{v:.2f}")

    current_dict_val = dict_ref[key]
    start_pos = current_dict_val / float(100_000_000 * 1e30) if is_mass else current_dict_val

    slider = ctk.CTkSlider(frame, from_=min_val, to=max_val, command=update_val)
    slider.set(start_pos)
    slider.pack(fill="x", padx=15, pady=(0, 10))
    
    self.ui_elements.append((slider, key, dict_ref, "slider", val_label, is_mass))
    update_val(start_pos)

  def create_switch(self, label_en, label_ar, dict_ref, key):
    frame = ctk.CTkFrame(self.main_frame, fg_color="#1E1E1E", corner_radius=10)
    frame.pack(fill="x", pady=5, padx=5)

    switch_var = ctk.BooleanVar(value=dict_ref[key])
    
    def toggle():
      dict_ref[key] = switch_var.get()

    switch = ctk.CTkSwitch(frame, text=f"{label_en} | {label_ar}", variable=switch_var, command=toggle, progress_color="#00ADB5")
    if dict_ref[key]: switch.select() 
    else: switch.deselect()
    
    switch.pack(pady=10, padx=15, anchor="w")
    
    self.ui_elements.append((switch, key, dict_ref, "switch", None, False))

  def create_widgets(self):
    self.create_section_header("PHYSICS", "الفيزياء")
    bh = AppSettings["BlackHole_Settings"]
    self.create_slider("Black Hole Mass", "كتلة الثقب", bh, "BlackHole_Mass", 1.0, 3.0, is_mass=True)
    self.create_slider("Black Hole Radius", "نصف القطر", bh, "BlackHole_Radius", 1, 10)

    self.create_section_header("ACCRETION DISK", "قرص التراكم")
    rng = bh["Rings"]
    self.create_slider("Particle Size", "حجم الجزيئات", rng, "Particle_Size", 1.0, 5.0)
    self.create_slider("Particle Amount", "عدد الجزيئات", rng, "Particle_Amount", 0, 700000, is_int=True)
    self.create_slider("Ring Radius", "حجم الحلقة", rng, "Ring_Size", 3, 15)
    self.create_slider("Disk Tilt", "ميلان الحلقة", rng, "BlackHole_RingRotationOffset", 0, 180)

    self.create_section_header("SPACETIME GRID", "نسيج الزمكان")
    st = AppSettings["SpaceTime_Settings"]
    self.create_switch("Enable Grid", "تفعيل الشبكة", st, "Enable_SpaceTime")
    self.create_slider("Gravity Depth", "عمق الجاذبية", st, "Curvature_Strength", 15, 100)
    self.create_slider("Resolution", "دقة الوضوح", st, "Resolution", 0.5, 2)
    self.create_slider("Smoothing", "التنعيم", st, "Smoothing_Factor", 0.25, 3)

  def update(self):
    self.root.update()
    return AppSettings

class Floor:
  def __init__(self):
    pass
  
  def drawWarpedSpacetime(self):
    settings = AppSettings["SpaceTime_Settings"]
    if not settings["Enable_SpaceTime"]:
        return

    size = settings["SpaceTime_Size"]
    spacing = settings["SpaceTime_Spacing"]
    res = settings["Resolution"]
    y_base = settings["SpaceTime_Y_Base"]
    strength = settings["Curvature_Strength"]
    smooth = settings["Smoothing_Factor"]
    bh_radius = AppSettings["BlackHole_Settings"]["BlackHole_Radius"]
    
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glColor4f(*settings["SpaceTime_Color"], settings["Color_Alpha"])
    
    glLineWidth(settings["Line_Width"])
    glBegin(GL_LINES)
    
    def get_warped_y(x, z):
        r = math.sqrt(x**2 + z**2)
        deformation = (strength * bh_radius) / (r + smooth)
        
        if settings["Show_Horizon_Limit"] and r < bh_radius * 0.9:
          return None 
        return y_base - deformation

    for z in np.arange(-size, size + res, res):
      for x in np.arange(-size, size, res):
        y1 = get_warped_y(x, z)
        y2 = get_warped_y(x + res, z)
        
        if y1 is not None and y2 is not None:
          glVertex3f(x, y1, z)
          glVertex3f(x + res, y2, z)

    for x in np.arange(-size, size + res, res):
      for z in np.arange(-size, size, res):
        y1 = get_warped_y(x, z)
        y2 = get_warped_y(x, z + res)
        if y1 is not None and y2 is not None:
          glVertex3f(x, y1, z)
          glVertex3f(x, y2, z + res) 
          
    glEnd()
    glLineWidth(1.0)
    glDisable(GL_BLEND)

class Starfield:
  """Static background starfield rendered on a large sphere around the scene.
  Purely cosmetic/atmospheric - generated once and drawn first each frame so
  it never occludes or gets depth-tested against the actual scene geometry."""

  def __init__(self):
    settings = AppSettings.get("Starfield_Settings", {})
    self.count = max(0, int(settings.get("Star_Count", 6000)))
    self.radius = settings.get("Star_Radius", 900.0)
    self.min_brightness = settings.get("Min_Brightness", 0.25)
    self.max_brightness = settings.get("Max_Brightness", 1.0)
    self.min_point_size = settings.get("Min_Point_Size", 1.0)
    self.max_point_size = settings.get("Max_Point_Size", 3.0)

    self.tiers = []
    self._generate_stars()

  def _generate_stars(self):
    """Builds the star positions/colors once. Stars are grouped into a few
    size tiers (most stars small+dim, a few large+bright) because legacy
    fixed-function GL_POINTS can't vary point size per-vertex without a
    shader - glPointSize is a single global state per glDrawArrays call."""
    if self.count <= 0:
      return

    tier_fractions = [0.75, 0.20, 0.05]
    tier_sizes = [
      self.min_point_size,
      (self.min_point_size + self.max_point_size) * 0.5,
      self.max_point_size,
    ]

    remaining = self.count
    last_idx = len(tier_fractions) - 1
    for i, frac in enumerate(tier_fractions):
      if i == last_idx:
        n = remaining
      else:
        n = min(int(self.count * frac), remaining)
        remaining -= n

      if n <= 0:
        continue

      theta = np.random.uniform(0, 2 * np.pi, n)
      phi = np.arccos(np.random.uniform(-1.0, 1.0, n))

      pos = np.zeros((n, 3), dtype=np.float32)
      pos[:, 0] = self.radius * np.sin(phi) * np.cos(theta)
      pos[:, 1] = self.radius * np.sin(phi) * np.sin(theta)
      pos[:, 2] = self.radius * np.cos(phi)

      brightness = np.random.uniform(self.min_brightness, self.max_brightness, n).astype(np.float32)
      colors = np.zeros((n, 4), dtype=np.float32)
      colors[:, 0] = np.clip(brightness * np.random.uniform(0.85, 1.0, n), 0, 1)
      colors[:, 1] = np.clip(brightness * np.random.uniform(0.85, 1.0, n), 0, 1)
      colors[:, 2] = np.clip(brightness * np.random.uniform(0.9, 1.0, n), 0, 1)
      colors[:, 3] = 1.0

      self.tiers.append((pos, colors, tier_sizes[i], n))

  def draw(self):
    # Mirrors ParticleAcceleration's dirty-check pattern: re-read settings
    # every frame (consistent with how the rest of the file behaves so the
    # panel can drive it later) but only rebuild the (potentially large)
    # position/color arrays when Star_Count or Star_Radius actually changed.
    settings = AppSettings.get("Starfield_Settings", {})
    new_count = max(0, int(settings.get("Star_Count", self.count)))
    new_radius = settings.get("Star_Radius", self.radius)
    if new_count != self.count or new_radius != self.radius:
      self.count = new_count
      self.radius = new_radius
      self.min_brightness = settings.get("Min_Brightness", self.min_brightness)
      self.max_brightness = settings.get("Max_Brightness", self.max_brightness)
      self.min_point_size = settings.get("Min_Point_Size", self.min_point_size)
      self.max_point_size = settings.get("Max_Point_Size", self.max_point_size)
      self.tiers = []
      self._generate_stars()

    if not self.tiers:
      return

    glDepthMask(GL_FALSE)
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_POINT_SMOOTH)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    glEnableClientState(GL_VERTEX_ARRAY)
    glEnableClientState(GL_COLOR_ARRAY)

    for pos, colors, size, n in self.tiers:
      glPointSize(size)
      glVertexPointer(3, GL_FLOAT, 0, pos)
      glColorPointer(4, GL_FLOAT, 0, colors)
      glDrawArrays(GL_POINTS, 0, n)

    glDisableClientState(GL_COLOR_ARRAY)
    glDisableClientState(GL_VERTEX_ARRAY)
    glPointSize(1.0)
    glDisable(GL_BLEND)
    glDepthMask(GL_TRUE)

def CalculateUnitDist(bhm, radius, ReturnKmPerUnit=False, ReturnToUnit=False, UnitAmount=0) -> float:
  """Bridges real-world Schwarzschild-radius physics (km) and OpenGL scene
  units, using the fact that the black hole's chosen scene `radius` always
  represents its Schwarzschild radius in km. All three modes derive from
  km_per_unit = (Schwarzschild radius in km) / (scene-unit radius):
    - default: returns the Schwarzschild radius itself, in scene units
      (i.e. how many scene units the event horizon should be drawn at).
    - ReturnKmPerUnit=True: returns km_per_unit, the real-world distance
      (km) that one scene unit represents - used to convert other scene
      distances into km.
    - ReturnToUnit=True: converts a real-world quantity `UnitAmount` (km,
      or km/s for velocities) into scene units, via UnitAmount / km_per_unit.

  Non-obvious: in default mode, `ehd_km / km_per_unit` algebraically reduces
  to exactly `radius` - the bhm-dependent terms cancel completely. So the
  event horizon's drawn size always equals the Radius slider regardless of
  Mass; Mass only matters through the other two modes (it changes km_per_unit,
  which affects orbital velocity/pull-force calculations elsewhere, but not
  the horizon's visual size). This may be intentional (visual radius kept
  independently controllable from mass) or an oversight in the original
  design - flagging it here since it's easy to assume otherwise.
  """
  constant_g = 6.67430e-11
  constant_c = 299792458

  ehd = (2*constant_g*bhm) / (constant_c**2)

  ehd_km = ehd / 1000
  
  km_per_unit = ehd_km / radius

  if ReturnKmPerUnit:
    return km_per_unit
  elif ReturnToUnit:
    return UnitAmount / km_per_unit

  return ehd_km / km_per_unit

class BlackHole:
  class ParticleAcceleration:
    def __init__(self, eventHorizonRadius, outer_limit):
      self.n = AppSettings["BlackHole_Settings"]["Rings"].get("Particle_Amount", 50000)
      self.radius = AppSettings["BlackHole_Settings"]["BlackHole_Radius"]
      
      self.eventHorizonRadius = eventHorizonRadius
      self.photonSphereRadius = eventHorizonRadius * 1.5
      self.outer_limit = outer_limit
      
      self.last_amount = self.n
      
      self.GConstant = 6.674e-11
      self.MConstant = 10**8 * 1.989e30

      self.SOL = CalculateUnitDist(AppSettings["BlackHole_Settings"]["BlackHole_Mass"], AppSettings["BlackHole_Settings"]["BlackHole_Radius"], ReturnToUnit=True, UnitAmount=299792458)
      
      self.aspect_ratio = 0.05
      self.height_distribution = AppSettings["BlackHole_Settings"]["Rings"]["Particle_Distribution"]
      self.max_disk_thickness_opengl = self.outer_limit * self.aspect_ratio
      self.half_height_opengl = self.max_disk_thickness_opengl / 2.0
      
      self.last_height_amount = self.height_distribution
      
      self.angle = np.random.uniform(0, np.pi * 2, self.n)
      self.height = np.random.uniform(-1, 1, self.n)
      self.height_factor = np.clip(np.random.normal(0, self.height_distribution, self.n), -0.5,  0.5)
      # Radial placement biased toward the outer disk relative to plain
      # uniform-in-r (which put particle DENSITY at 1/r - each successive
      # annulus has more area but the same particle count, so the disk read
      # as a thin haze rather than a solid-looking ring), but NOT fully
      # area-uniform (r = sqrt(uniform(inner^2, outer^2))) either - that
      # profile equalizes density everywhere by moving mass from the inner
      # disk to the (mostly off-frustum, at default zoom) outer rim: with
      # this disk's inner/outer radii, full area-uniform put only ~4% of
      # particles inside r=9 versus ~20% for plain uniform-in-r, which
      # gutted the bright, glow_peak/core_heat-dominated inner region that
      # Finding 1 was actually about. The u**0.7 exponent below lands
      # between the two (~8% inside r=9) - denser than pure area-uniform in
      # the inner disk, still meaningfully less inner-crowded than the
      # original 1/r falloff.
      self.dist = self.eventHorizonRadius + (self.outer_limit - self.eventHorizonRadius) * np.random.uniform(0, 1, self.n) ** 0.7
      # Stable per-particle brightness jitter - generated once (here and in
      # generate_particles) rather than every frame, so particles don't flicker.
      self.variation = np.random.uniform(0.8, 1.2, self.n)

      self.last_radius_amount = self.radius
      self.gas_text_id = self.create_gas_texture()
      
      self.color = [1, 1, 1, 1]
    
    def generate_particles(self):
      self.angle = np.random.uniform(0, np.pi * 2, self.n)
      self.height = np.random.uniform(-1, 1, self.n)
      self.height_factor = np.clip(np.random.normal(0, self.height_distribution, self.n), -0.5, 0.5)
      # Radial placement - see the matching comment in __init__.
      self.dist = self.eventHorizonRadius + (self.outer_limit - self.eventHorizonRadius) * np.random.uniform(0, 1, self.n) ** 0.7
      self.variation = np.random.uniform(0.8, 1.2, self.n)

    def update(self):
      self.n = AppSettings["BlackHole_Settings"]["Rings"].get("Particle_Amount", 50000)
      self.radius = AppSettings["BlackHole_Settings"]["BlackHole_Radius"]
      # BlackHole.__init__ constructs this object with eventHorizonRadius*1.2
      # (so the disk's inner edge sits outside the true horizon, matching the
      # shader's uDiskInner) - this recompute must apply the same *1.2 factor
      # or it silently desyncs the disk's inner-edge/respawn-floor radius from
      # what the shader assumes every frame after the first. outer_limit,
      # however, must stay derived from the RAW (un-multiplied) horizon
      # radius - it has to keep matching BlackHole.ISCO_OuterDiskEdge_Radius
      # and GravitationalLensing.draw's disk_outer, which are both
      # raw_horizon * Ring_Size, not (raw_horizon*1.2) * Ring_Size.
      raw_horizon_radius = CalculateUnitDist(AppSettings["BlackHole_Settings"]["BlackHole_Mass"], self.radius)
      self.eventHorizonRadius = raw_horizon_radius * 1.2
      self.outer_limit = raw_horizon_radius * AppSettings["BlackHole_Settings"]["Rings"]["Ring_Size"]

      self.SOL = CalculateUnitDist(AppSettings["BlackHole_Settings"]["BlackHole_Mass"], AppSettings["BlackHole_Settings"]["BlackHole_Radius"], ReturnToUnit=True, UnitAmount=299792458)
      
      self.aspect_ratio = 0.05
      self.height_distribution = AppSettings["BlackHole_Settings"]["Rings"]["Particle_Distribution"]
      self.max_disk_thickness_opengl = self.outer_limit * self.aspect_ratio
      self.half_height_opengl = self.max_disk_thickness_opengl / 2.0
      
      if self.last_amount != self.n or self.height_distribution != self.last_height_amount or self.radius != self.last_radius_amount:
        self.generate_particles()
        self.last_amount = self.n
        self.last_height_amount = self.height_distribution
        self.last_radius_amount = self.radius
      
      self.pos = np.zeros((self.n, 3), dtype=np.float32)
      self.colors = np.zeros((self.n, 4), dtype=np.float32)
      
      self.Vel = np.sqrt((2 * self.GConstant * self.MConstant) / ((CalculateUnitDist(AppSettings["BlackHole_Settings"]["BlackHole_Mass"], AppSettings["BlackHole_Settings"]["BlackHole_Radius"], ReturnKmPerUnit=True) * self.dist) * 1000))
      self.velocity = np.clip(CalculateUnitDist(AppSettings["BlackHole_Settings"]["BlackHole_Mass"], AppSettings["BlackHole_Settings"]["BlackHole_Radius"], ReturnToUnit=True, UnitAmount=self.Vel), 0, self.SOL)
      
      bh_Mass = CalculateUnitDist(AppSettings["BlackHole_Settings"]["BlackHole_Mass"], AppSettings["BlackHole_Settings"]["BlackHole_Radius"])
      r_eff = self.dist + 0.01
      self.angle += (0.01 * np.sqrt(bh_Mass)) / np.sqrt(r_eff)
      self.pullForce = (0.002 * bh_Mass) / (r_eff ** 2)
      self.dist -= self.pullForce
      
      mask = self.dist <= self.eventHorizonRadius
      num_respawn = np.sum(mask)
      if num_respawn > 0:
        self.dist[mask] = np.random.uniform(self.outer_limit * 0.8, self.outer_limit, num_respawn)
        self.angle[mask] = np.random.uniform(0, 2 * np.pi, num_respawn)
        
        self.height_factor[mask] = np.clip(np.random.normal(0, self.height_distribution, num_respawn), -0.5, 0.5)
      
      # Position must come from the accumulated angle alone - multiplying by
      # self.velocity here would make azimuth jump around instead of advancing
      # smoothly, since velocity is a per-particle magnitude, not a rate.
      sin_theta = np.sin(self.angle)
      cos_theta = np.cos(self.angle)
      self.pos[:, 0] = self.dist * cos_theta
      self.pos[:, 1] = self.dist * (self.dist * self.aspect_ratio) * self.height_factor
      self.pos[:, 2] = self.dist * sin_theta
      
      t = np.clip((self.dist - self.eventHorizonRadius) / (self.outer_limit - self.eventHorizonRadius), 0, 1)
      
      core_heat = np.exp(-10.0 * t)
      glow_peak = np.exp(-4.0 * (t - 0.15)**2)
      outer_dust = np.exp(-1.5 * (1.0 - t)**2)
      
      self.colors[:, 0] = np.clip(outer_dust + glow_peak + core_heat, 0, 1)
      self.colors[:, 1] = np.clip(glow_peak * 0.7 + core_heat, 0, 1)
      self.colors[:, 2] = np.clip(core_heat * 0.7 + glow_peak * 0.2, 0, 1)

      # --- Doppler beaming: the side of the disk orbiting toward the camera
      # reads brighter, the receding side dimmer. Approximated in the disk's
      # own local space (pre ring-tilt/translate) by rotating the camera
      # position into that space by the current tilt offset - self.pos here
      # is local-space, since BlackHole.draw applies the tilt/translate via
      # the GL modelview matrix afterwards. Note BlackHole.draw actually
      # applies that rotate+translate twice (once for the sphere, again for
      # the ring) - a pre-existing quirk elsewhere in the file - so this is
      # an approximation that's exact at the default tilt and drifts slightly
      # at large tilt values; out of scope to fix here.
      cam_pos = globals().get('glCameraPosition', AppSettings["Camera_Settings"].get("Camera_Offset", [0.0, 15.0, 15.0]))
      ring_offset_deg = AppSettings["BlackHole_Settings"]["Rings"].get("BlackHole_RingRotationOffset", 90)
      bh_pos = AppSettings["BlackHole_Settings"]["BlackHole_Position"]
      inv_theta = math.radians(-ring_offset_deg)
      cos_i, sin_i = math.cos(inv_theta), math.sin(inv_theta)
      cam_rel_x = cam_pos[0] - bh_pos[0]
      cam_rel_y = cam_pos[1] - bh_pos[1]
      cam_rel_z = cam_pos[2] - bh_pos[2]
      cam_local_x = cam_rel_x
      cam_local_y = cam_rel_y * cos_i - cam_rel_z * sin_i
      cam_local_z = cam_rel_y * sin_i + cam_rel_z * cos_i

      dx = cam_local_x - self.pos[:, 0]
      dy = cam_local_y - self.pos[:, 1]
      dz = cam_local_z - self.pos[:, 2]
      to_cam_len = np.sqrt(dx * dx + dy * dy + dz * dz)
      to_cam_len[to_cam_len < 1e-6] = 1e-6

      tangent_x = -sin_theta
      tangent_z = cos_theta

      beaming = np.clip((tangent_x * dx + tangent_z * dz) / to_cam_len, -1.0, 1.0)
      doppler_factor = 1.0 + 0.3 * beaming

      # Subtle photon-ring style brightness bump right at the inner disk edge.
      photon_ring_boost = 1.0 + 0.5 * np.exp(-60.0 * (t - 0.04) ** 2)
      brightness_boost = doppler_factor * photon_ring_boost

      self.colors[:, :3] *= self.variation[:, np.newaxis]
      self.colors[:, :3] *= brightness_boost[:, np.newaxis]

      # RGB above is already clipped to [0,1] per-channel before this point and
      # the disk uses additive blending (GL_SRC_ALPHA, GL_ONE), so most of the
      # brightening/dimming from beaming would otherwise be lost to clamping.
      # Alpha is where the headroom actually lives, so fold the boost in there
      # too - that's what makes the approaching side visibly glow instead of
      # just tinting. Ceiling raised from the original 0.3 (which made the
      # ~100k-particle disk read as a barely-visible dust haze rather than a
      # disk) to 0.42 - kept short of the 0.3->0.6-0.65 range floated
      # elsewhere, since this cap now also combines with a larger particle
      # count and bigger point sprites (see Particle_Amount/Particle_Size
      # defaults) and additive blending stacks all three multiplicatively;
      # pushing further risked the inner disk clipping to flat white and
      # losing the core_heat/glow_peak color ramp entirely.
      self.colors[:, 3] = np.clip(0.18 * (1.0 - t**0.5) * self.variation * brightness_boost, 0, 0.42)

      # --- Visual-only lensing bend (draw-time only, NOT physics): self.pos
      # above stays the true orbital position used for pull force, respawn,
      # and the Doppler beaming block - none of that is touched. This block
      # instead builds self.renderPos, a separate array only ever consumed by
      # draw()'s glVertexPointer, so particles passing near the hole on the
      # far side (from the camera's view) appear pushed outward in screen
      # space around the silhouette - a lightweight stand-in for the real
      # ray-bending the GravitationalLensing shader does independently for
      # starlight, since without this the disk particles were rendered via a
      # completely ordinary straight-line projection with nothing coupling
      # them to that shader's math.
      #
      # Uses the DOUBLED tilt (-2*ring_offset_deg, matching uRingTiltRad /
      # toDiskLocal in the shader) to build the camera-local view axis below,
      # not the single-tilt approximation the Doppler block above uses (that
      # block documents its single-tilt choice as drifting at large tilt
      # values - reusing it here would misalign the bend with where the disk
      # actually renders).
      bend_theta = math.radians(-2.0 * ring_offset_deg)
      cos_b, sin_b = math.cos(bend_theta), math.sin(bend_theta)
      cam_b_x = cam_rel_x
      cam_b_y = cam_rel_y * cos_b - cam_rel_z * sin_b
      cam_b_z = cam_rel_y * sin_b + cam_rel_z * cos_b
      cam_b_len = max(math.sqrt(cam_b_x**2 + cam_b_y**2 + cam_b_z**2), 1e-6)
      view_x, view_y, view_z = cam_b_x / cam_b_len, cam_b_y / cam_b_len, cam_b_z / cam_b_len

      # depth = how far along the camera->hole axis each particle sits;
      # negative means the particle is on the far side of the hole as seen
      # from the camera (a candidate to be visually "wrapped" around it).
      depth = self.pos[:, 0] * view_x + self.pos[:, 1] * view_y + self.pos[:, 2] * view_z
      perp_x = self.pos[:, 0] - depth * view_x
      perp_y = self.pos[:, 1] - depth * view_y
      perp_z = self.pos[:, 2] - depth * view_z
      b_len = np.sqrt(perp_x**2 + perp_y**2 + perp_z**2)
      b_safe = np.maximum(b_len, 1e-6)

      # Deflection-like falloff (push ~ horizonR^2 / impact-parameter),
      # gated to only affect particles that are both behind the hole from
      # the camera's viewpoint and within ~2.5x this object's (already-1.2x)
      # eventHorizonRadius of the camera->hole axis. Push coefficient raised
      # 0.6->2.2 by request ("refraction... barely noticeable") - the
      # physically-scaled push was too subtle to read against particles
      # this size; this is a deliberately exaggerated stylized smear, not a
      # rigorous geodesic, same spirit as the shader's own Bend_Strength.
      bend_influence_radius = self.eventHorizonRadius * 2.5
      push = 2.2 * (self.eventHorizonRadius ** 2) / np.maximum(b_safe, self.eventHorizonRadius)
      gate_behind = np.clip(np.clip(-depth, 0.0, None) / bend_influence_radius, 0.0, 1.0)
      gate_near = np.clip(1.0 - b_len / bend_influence_radius, 0.0, 1.0)
      gate = gate_behind * gate_near

      self.renderPos = self.pos.copy()
      self.renderPos[:, 0] += (perp_x / b_safe) * push * gate
      self.renderPos[:, 1] += (perp_y / b_safe) * push * gate
      self.renderPos[:, 2] += (perp_z / b_safe) * push * gate

    def create_gas_texture(self):
      size = 32
      data = np.zeros((size, size, 4), dtype='uint8')
      for y in range(size):
        for x in range(size):
          dx, dy = x - size//2, y - size//2
          dist = (dx**2 + dy**2)**0.5
          alpha = max(0, 255 * (1 - (dist / (size//2))**2))
          data[y, x] = [255, 255, 255, int(alpha)]

      tex_id = glGenTextures(1)
      glBindTexture(GL_TEXTURE_2D, tex_id)
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, data)
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
      return tex_id
  
    def draw(self):
      glEnable(GL_BLEND)
      glBlendFunc(GL_SRC_ALPHA, GL_ONE)
      
      glEnable(GL_POINT_SPRITE)
      glEnable(GL_TEXTURE_2D)
      glBindTexture(GL_TEXTURE_2D, self.gas_text_id)
      
      glTexEnvi(GL_POINT_SPRITE, GL_COORD_REPLACE, GL_TRUE)
      
      glEnableClientState(GL_VERTEX_ARRAY)
      glEnableClientState(GL_COLOR_ARRAY)
      
      glPointSize(AppSettings["BlackHole_Settings"]["Rings"]["Particle_Size"])

      # renderPos (not pos) - see update()'s visual-only bend block. pos
      # remains the true physics position; renderPos is pos plus a small
      # camera-relative displacement so particles passing behind the hole
      # visibly curve/smear outward instead of rendering via a plain
      # straight-line projection.
      glVertexPointer(3, GL_FLOAT, 0, self.renderPos)
      glColorPointer(4, GL_FLOAT, 0, self.colors)
      
      glDrawArrays(GL_POINTS, 0, self.n)
      
      glDisableClientState(GL_COLOR_ARRAY)
      glDisableClientState(GL_VERTEX_ARRAY)
      glDisable(GL_TEXTURE_2D)
      glDisable(GL_POINT_SPRITE)
      glDisable(GL_BLEND)
      
  def __init__(self):
    radius = AppSettings["BlackHole_Settings"].get("BlackHole_Radius", 2.0)
    self.detail = AppSettings["BlackHole_Settings"].get("BlackHole_Detail", 32)
    self.color = [0, 0, 0, 1]
    
    self.eventHorizonRadius = CalculateUnitDist(AppSettings["BlackHole_Settings"]["BlackHole_Mass"], radius)
    self.ISCO_OuterDiskEdge_Radius = self.eventHorizonRadius * AppSettings["BlackHole_Settings"]["Rings"]["Ring_Size"]
    
    self.quadric = gluNewQuadric()

    self.bhRing = self.ParticleAcceleration(
      self.eventHorizonRadius * 1.2,
      self.ISCO_OuterDiskEdge_Radius
      )
  
  def draw(self):
    radius = AppSettings["BlackHole_Settings"].get("BlackHole_Radius", 2.0)
    ringRotationOffset = AppSettings["BlackHole_Settings"]["Rings"].get("BlackHole_RingRotationOffset", 90)
    
    glDisable(GL_BLEND)
    glColor4fv(self.color)
    
    glRotatef(ringRotationOffset, 1, 0, 0)
    glTranslatef(*AppSettings["BlackHole_Settings"]["BlackHole_Position"])
    
    gluSphere(self.quadric, radius, self.detail, self.detail)
    
    glPushMatrix()    
    glEnable(GL_BLEND)
    glDepthMask(GL_FALSE)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glEnable(GL_POINT_SMOOTH)
    self.bhRing.update()
    
    glRotatef(ringRotationOffset, 1, 0, 0)
    glTranslatef(*AppSettings["BlackHole_Settings"]["BlackHole_Position"])
    glPointSize(2)
    
    self.bhRing.draw()
    
    glDepthMask(GL_TRUE)
    glPopMatrix()

class GravitationalLensing:
  """Fullscreen ray-marched fragment-shader background pass that renders the
  Einstein-ring look (background starlight bent around the black hole).

  This is intentionally NOT an FBO/render-to-texture + screen-space warp:
  Display_Settings["Color_Accuracy"] requests 34x MSAA (no driver supports
  that, so it's already silently clamped to whatever the driver allows),
  and an FBO attachment sized at startup would still need its own resize
  handling to track the real framebuffer (see Initalize.handleResize,
  which keeps glViewport/gluPerspective in sync on VIDEORESIZE instead).
  Screen-space UV warping also can't show background that the primary
  render never covered (the "wraps over the top of the hole" look).

  Instead this draws a raw clip-space quad (drawn with the projection/
  modelview matrices temporarily reset to identity - see Initalize.runSetup
  for the surrounding GL state save/restore) and, per pixel, ray-marches a
  view ray from the camera, bending it via a simplified inverse-square
  attraction term (same spirit as BlackHole.ParticleAcceleration.update's
  `pullForce`, and as CalculateUnitDist's simplified physics elsewhere in
  this file) toward the black hole's world position. This is a real-time
  Newtonian-style deflection approximation, NOT a solved geodesic
  integrator - it will not be metrically exact, only visually plausible.

  Uses GLSL #version 120 (old-style gl_Vertex/gl_FragColor, no core-profile
  `attribute`/`out` syntax) since pygame's GL context here is a legacy
  compatibility profile, not core - this keeps the shader coexisting
  cleanly with the rest of the file's glBegin/glEnd fixed-function code.

  Compilation is wrapped in try/except: if it fails on this machine's
  driver, `self.available` stays False and draw() becomes a no-op,
  degrading gracefully to the existing CPU-side Starfield + glClearColor
  background (see the Enable_Lensing check in runSetup).
  """

  VERTEX_SRC = """
  #version 120
  void main()
  {
    // gl_Vertex holds whatever we feed via glVertex2f() for the fullscreen
    // quad below; the caller already resets projection/modelview to
    // identity before drawing it, so this maps straight to clip space -
    // no MVP transform needed here.
    gl_Position = vec4(gl_Vertex.xy, 0.0, 1.0);
  }
  """

  FRAGMENT_SRC = """
  #version 120
  #define MAX_STEPS 128

  uniform mat4 uInvProjection;
  uniform mat4 uInvModelview;
  uniform vec3 uCameraPos;
  uniform vec3 uBlackHolePos;
  uniform float uEventHorizonRadius;
  uniform float uBendStrength;
  uniform int uRayMarchSteps;
  uniform float uMaxDistance;
  uniform vec2 uViewport;
  // Disk-plane params, mirroring BlackHole.ParticleAcceleration's own inner/
  // outer radius and BlackHole.draw's tilt, so the lensed disk image the
  // shader draws lines up with where the real particle disk actually is.
  uniform float uRingTiltRad;
  uniform float uDiskInner;
  uniform float uDiskOuter;
  uniform float uDiskOpacity;
  // Separate from uDiskOuter on purpose - see diskShade's comment. uDiskOuter
  // (the real particle disk's true outer radius, ~10x horizonR by default)
  // is used only to decide WHETHER a plane crossing counts as hitting the
  // disk at all. uDiskColorOuter is a much tighter radius used only to
  // normalize the color/alpha ramp, so the glow's visible extent stays
  // contained even though the disk's true geometric extent is huge.
  uniform float uDiskColorOuter;

  // Simple hash-based procedural starfield - no textures/CPU geometry
  // involved, just a pseudo-random threshold per direction "cell". This is
  // a standard, well-known GLSL trick, not an attempt to sample the CPU
  // Starfield class's actual star positions (which would require rendering
  // it to a texture/cubemap first - the exact FBO complexity being avoided).
  float hash13(vec3 p)
  {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
  }

  vec3 starColor(vec3 dir)
  {
    // Cell density must be high enough that lensing distortion has enough
    // stars to bend for the effect to read at all - at 80.0 there were only
    // ~200 stars across the whole sky (~10 on screen at 45deg FOV), nowhere
    // near enough substrate to see bending. 600.0 gives ~11k stars sky-wide.
    float scale = 600.0;
    vec3 scaledPos = dir * scale;
    vec3 cell = floor(scaledPos);
    vec3 cellFrac = fract(scaledPos);

    float h = hash13(cell);
    float isStar = step(0.9975, h);

    // Jitter the star's position within its cell and fall off smoothly
    // around it, so each star reads as a soft round dot instead of a
    // hard-edged filled square (not a physically rigorous 3D offset, just a
    // cheap 2D jitter using two of the three fractional cell coordinates -
    // fine for a non-physical procedural backdrop).
    vec2 jitter = vec2(hash13(cell + vec3(11.1, 2.3, 7.7)), hash13(cell + vec3(3.3, 9.9, 1.1)));
    float d = length(cellFrac.xy - jitter);
    float glow = smoothstep(0.5, 0.0, d);

    float brightness = hash13(cell + vec3(7.13, 3.71, 1.91));
    return vec3(isStar * glow * (0.4 + 0.6 * brightness));
  }

  // Rotates a world-space offset from the black hole into the disk's local
  // frame (tilt about X only) so its local Y is "height above/below the
  // disk plane" and local XZ radius can be compared against the disk's
  // inner/outer radii. uRingTiltRad is passed in as -2*ringRotationOffset,
  // NOT -1x: BlackHole.draw() applies glRotatef(ringRotationOffset,...)
  // once before drawing the sphere, then applies it AGAIN inside the pushed
  // matrix before drawing the actual particle ring - so the real particle
  // disk sits at 2x the configured tilt angle (the sphere doesn't reveal
  // this since it's rotationally symmetric). Using -1x here would put this
  // lensed-disk plane at half the real disk's tilt. This IS the doubled
  // transform, matched exactly - unlike the CPU Doppler-beaming code
  // elsewhere in this file, which only compensates for a single rotation
  // and is documented there as drifting at large tilt values.
  vec3 toDiskLocal(vec3 worldPos)
  {
    vec3 rel = worldPos - uBlackHolePos;
    float c = cos(uRingTiltRad);
    float s = sin(uRingTiltRad);
    return vec3(rel.x, rel.y * c - rel.z * s, rel.y * s + rel.z * c);
  }

  // Mirrors ParticleAcceleration.update()'s core_heat/glow_peak/outer_dust
  // color ramp (same formulas, same t = normalized radius in [0,1]). Alpha
  // is loosely based on that method's per-particle alpha ramp but scaled by
  // uDiskOpacity - the CPU disk looks bright because ~100k additively
  // blended particles stack up per pixel, while this shader only samples a
  // single plane crossing per pixel, so reusing the raw per-particle alpha
  // (~0.15 peak) unscaled renders nearly invisibly against the starfield.
  // uDiskOpacity (Lensing_Settings["Disk_Lensing_Opacity"], default 4.0)
  // brings this up to something actually visible without going fully
  // opaque - see diskShade's call site for how it's composited (translucent
  // "over" blend, not a replacement for the particle disk drawn on top).
  vec4 diskShade(float r, vec2 localXZ)
  {
    // Normalizing against uDiskColorOuter (a tight visual radius) rather
    // than uDiskOuter (the disk's true ~10x-horizonR geometric extent) is
    // the fix for two things at once: (1) a first attempt at spanning the
    // disk's full true size made the glow a smooth continuous gradient
    // reaching almost the whole screen - the real particle disk looks
    // contained at that same true size only because it's SPARSE individual
    // points, not a continuous gradient, so matching "true size" literally
    // for a continuous shader effect looks far bigger than the sparse
    // particle cloud at the same radius; (2) it lets the color ramp below
    // (white core -> orange -> red) actually play out over a visually
    // reasonable radius instead of being squeezed into the first few
    // percent of an enormous true range.
    float t = clamp((r - uDiskInner) / max(uDiskColorOuter - uDiskInner, 0.0001), 0.0, 1.0);
    float core_heat = exp(-10.0 * t);
    float glow_peak = exp(-4.0 * (t - 0.15) * (t - 0.15));
    float outer_dust = exp(-1.5 * (1.0 - t) * (1.0 - t));
    vec3 col;
    col.r = clamp(outer_dust + glow_peak + core_heat, 0.0, 1.0);
    col.g = clamp(glow_peak * 0.7 + core_heat, 0.0, 1.0);
    col.b = clamp(core_heat * 0.7 + glow_peak * 0.2, 0.0, 1.0);
    // Grain: without this, the shader glow is a perfectly smooth gradient
    // sitting right next to the CPU particle disk's inherently speckled,
    // grainy point cloud - the two visibly didn't read as the same medium.
    // Reuse the existing hash13 (same one the starfield uses) on the
    // world-space crossing position, at a scale comparable to the star
    // cell size, to break up the smoothness into a speckled texture that
    // sits closer to how the additive particle points actually look.
    float grain = 0.55 + 0.65 * hash13(vec3(localXZ * 4.0, r * 0.7));
    float alpha = clamp(uDiskOpacity * 0.15 * (1.0 - sqrt(t)) * grain, 0.0, 0.85);
    return vec4(col, alpha);
  }

  void main()
  {
    // Reconstruct a world-space view ray for this pixel by unprojecting
    // the NDC near/far points through the inverse projection then inverse
    // modelview, dividing by w only at the very end (valid because the
    // modelview matrix here is affine - its last row is [0,0,0,1] - so it
    // doesn't touch the w produced by the perspective inverse-projection
    // step). Standard "unproject" technique.
    vec2 ndc = (gl_FragCoord.xy / uViewport) * 2.0 - 1.0;

    vec4 nearW = uInvModelview * (uInvProjection * vec4(ndc, -1.0, 1.0));
    vec4 farW  = uInvModelview * (uInvProjection * vec4(ndc,  1.0, 1.0));
    nearW /= nearW.w;
    farW  /= farW.w;

    vec3 dir = normalize(farW.xyz - nearW.xyz);
    vec3 pos = uCameraPos;

    float horizonR = max(uEventHorizonRadius, 0.0001);
    float horizonR2 = horizonR * horizonR;
    float maxDist = max(uMaxDistance, 1.0);
    float maxDist2 = maxDist * maxDist;

    // NOTE: deliberately not using clamp(int, int, int) here - GLSL 120
    // only guarantees clamp() for float/vec genTypes, and at least one
    // real driver tested against (Intel, GLSL 4.60 compat context) resolves
    // it to the float overload and then fails to implicitly convert the
    // result back to int ("cannot convert from float to highp int"). Do it
    // by hand instead.
    int steps = uRayMarchSteps;
    if (steps < 1) steps = 1;
    if (steps > MAX_STEPS) steps = MAX_STEPS;

    // Deflection scales with the event-horizon radius itself (real
    // Schwarzschild deflection is ~ 2*Rs / impact-parameter), so bending
    // strength stays proportionally correct if the user changes the Radius
    // slider, rather than needing a re-tuned magic constant. NOTE: the Mass
    // slider does NOT affect this - see CalculateUnitDist's docstring in the
    // Python source, its default-mode return is algebraically independent
    // of mass (the bhm terms cancel), so uEventHorizonRadius always equals
    // the Radius slider value regardless of Mass.
    float effectiveBend = uBendStrength * horizonR;

    // Real deflection falls off as 1/impact-parameter and is only visually
    // significant within a few Rs. Earlier passes (15x, 4x, 2x, 1.6x) kept
    // leaving a visible gap between the sphere's edge and where the glow
    // stops. This is a stylized approximation, not a rigorous geodesic
    // solve, so - by explicit user request to have this hug the horizon as
    // closely as possible - this now goes tighter than the "real" 1.5x
    // photon-sphere radius that earlier passes treated as a hard floor.
    // 1.35x keeps a thin but still-visible bending shell just outside the
    // drawn sphere; fade starts at 1.05x, right at the sphere's own edge.
    float influenceRadius = horizonR * 1.35;
    float influenceFadeStart = horizonR * 1.05;

    bool hitHorizon = false;
    // Front-to-back alpha accumulation (standard "over" compositing) instead
    // of stopping at the first disk crossing - the disk is optically thin
    // (same translucent alpha as the CPU particle cloud, see diskShade), so
    // a ray can graze it, keep bending, and cross it again further along
    // its path (this is exactly the "far side wraps over the top" cue);
    // stopping at the first hit would also make it opaque, which alone
    // would hide the real particle disk drawn on top of this pass.
    vec3 accumColor = vec3(0.0);
    float accumAlpha = 0.0;
    vec3 prevPos = pos;
    // Caps how many plane crossings can contribute per ray. Without this, a
    // ray traveling nearly parallel to the disk plane over the long march
    // (out to uMaxDistance, hundreds of units) could re-cross it many times,
    // and each crossing adding even a small amount of alpha compounds into a
    // large total - this was the other half (along with uDiskColorOuter
    // above) of why an earlier attempt at the disk's full true size covered
    // almost the entire screen instead of staying near the hole.
    int diskCrossCount = 0;

    for (int i = 0; i < MAX_STEPS; i++)
    {
      if (i >= steps) break;

      vec3 rel = pos - uBlackHolePos;
      float dist2 = dot(rel, rel);

      if (dist2 < horizonR2)
      {
        hitHorizon = true;
        break;
      }
      if (dist2 > maxDist2)
      {
        break;
      }

      float dist = sqrt(dist2);

      // Adaptive step size: fine near the hole (so a ray can't "tunnel"
      // through the horizon or skip past the region where curvature
      // actually matters in one oversized jump), coarse far away (where
      // the ray is essentially straight) - lets a fixed step budget
      // (uRayMarchSteps) cover the full uMaxDistance range. Coefficients
      // tightened from an earlier 0.25/0.15/0.1 pass: at the default camera
      // distance (~21 units) with horizonR=3, a 0.25 coefficient produced
      // steps (~5) bigger than the horizon itself near closest approach,
      // enough to jump clean past the strong-bending region and produce a
      // chunky/asymmetric ring.
      float stepSize = clamp(dist * 0.15, horizonR * 0.05, maxDist * 0.08);

      if (dist < influenceRadius)
      {
        // 1.0 inside influenceFadeStart, smoothly down to 0.0 at
        // influenceRadius - avoids a hard on/off boundary that would itself
        // show up as a faint discontinuity ring in the star warping.
        float falloff = 1.0 - smoothstep(influenceFadeStart, influenceRadius, dist);
        vec3 accel = normalize(-rel) * (effectiveBend / max(dist2, 0.0001)) * falloff;
        dir = normalize(dir + accel * stepSize);
      }

      prevPos = pos;
      pos += dir * stepSize;

      // Disk-plane crossing check: the accretion disk particles are drawn
      // separately by the fixed-function pipeline with zero knowledge of
      // this shader, so light bent around the hole never picked up the
      // disk's image before - this is what puts the disk into the lensed
      // path itself, including the "far side wraps over the top" look for
      // rays that curve enough to cross the plane while still close to the
      // hole. Detected via a sign change in local-Y between this step and
      // the last (bisected once against the actual pos/prevPos - looking at
      // local Y only tells us a crossing occurred somewhere on that
      // segment, not exactly where, so a single supersample here would find
      // a slightly-off radius on a curving segment; deemed acceptable for a
      // real-time approximation given step sizes are already small this
      // close to the disk).
      vec3 prevLocal = toDiskLocal(prevPos);
      vec3 curLocal = toDiskLocal(pos);
      if (prevLocal.y * curLocal.y < 0.0)
      {
        float crossT = prevLocal.y / (prevLocal.y - curLocal.y);
        vec3 crossLocal = mix(prevLocal, curLocal, crossT);
        // toDiskLocal is a pure rotation of (worldPos - uBlackHolePos), so it
        // preserves length; crossLocal.y is exactly 0 by construction of
        // crossT, so length(crossLocal.xz) here also equals the true 3D
        // distance from the black hole to the crossing point - directly
        // comparable to influenceRadius/influenceFadeStart below without
        // needing a separate distance computation.
        float r = length(crossLocal.xz);
        // The EXISTENCE gate (r > uDiskInner && r < uDiskOuter) matches the
        // real particle disk's true full extent, so a crossing anywhere the
        // real disk actually is can contribute. What actually shows up
        // on-screen is separately controlled by diskShade's uDiskColorOuter-
        // based alpha falloff (contained, not the full true radius) and the
        // diskCrossCount cap just below (stops unbounded re-crossing alpha
        // pileup over the long march) - see those two for why this doesn't
        // repeat the "covers almost the whole screen" regression.
        if (r > uDiskInner && r < uDiskOuter && diskCrossCount < 2)
        {
          diskCrossCount++;
          vec4 disk = diskShade(r, crossLocal.xz);
          float contribution = (1.0 - accumAlpha) * disk.a;
          accumColor += contribution * disk.rgb;
          accumAlpha += contribution;
          // Deliberately no break (just capped via diskCrossCount above) -
          // keep marching so a second crossing further along this bent path
          // (or the horizon) still gets a chance to contribute/terminate.
        }
      }
    }

    // Composite the accumulated translucent disk glow over whatever's
    // behind it: pure black if the ray eventually plunged into the horizon
    // (this is what gives the sphere's silhouette a hard, readable edge -
    // keep it pure black, don't tint this branch), otherwise the procedural
    // starfield in whatever direction it escaped, lightly tinted with the
    // same near-black used by Initalize's glClearColor. This pass draws a
    // fullscreen opaque quad (alpha forced to 1.0 below) BEFORE the grid/
    // sphere/disk each frame, so with lensing enabled (the default) it fully
    // overwrites glClearColor - without this tint here, changing the clear
    // color alone would have zero visible effect, since this quad covers
    // every pixel of it. Matching the two keeps the sphere-vs-background
    // contrast the same whether or not the shader is available.
    vec3 background = hitHorizon ? vec3(0.0) : starColor(normalize(dir)) + vec3(0.02, 0.02, 0.04);
    vec3 finalColor = accumColor + (1.0 - accumAlpha) * background;
    gl_FragColor = vec4(finalColor, 1.0);
  }
  """

  def __init__(self):
    self.available = False
    self.program = None
    self.uniforms = {}

    try:
      self.program = compileProgram(
        compileShader(self.VERTEX_SRC, GL_VERTEX_SHADER),
        compileShader(self.FRAGMENT_SRC, GL_FRAGMENT_SHADER),
      )
      self.available = True
    except Exception as e:
      print(f"[GravitationalLensing] Shader compile/link failed - falling back to the CPU starfield. Error: {e}")
      self.available = False
      self.program = None

    if self.available:
      try:
        for name in (
          "uInvProjection", "uInvModelview", "uCameraPos", "uBlackHolePos",
          "uEventHorizonRadius", "uBendStrength", "uRayMarchSteps",
          "uMaxDistance", "uViewport", "uRingTiltRad", "uDiskInner", "uDiskOuter",
          "uDiskOpacity", "uDiskColorOuter",
        ):
          self.uniforms[name] = glGetUniformLocation(self.program, name)
      except Exception as e:
        print(f"[GravitationalLensing] Failed to resolve uniform locations - falling back to the CPU starfield. Error: {e}")
        self.available = False

  def draw(self, screenSize, cameraPosition):
    """Draws the fullscreen lensing background if the shader compiled and
    Enable_Lensing is on. Returns True if it actually rendered (so the
    caller can skip the redundant flat CPU Starfield draw that frame),
    False otherwise (shader unavailable/disabled - caller should fall back
    to Starfield.draw() as before)."""
    settings = AppSettings.get("Lensing_Settings", {})
    if not self.available or not settings.get("Enable_Lensing", True):
      return False

    bh_settings = AppSettings["BlackHole_Settings"]
    event_horizon_radius = CalculateUnitDist(bh_settings["BlackHole_Mass"], bh_settings["BlackHole_Radius"])
    bh_pos = bh_settings["BlackHole_Position"]
    # Same inner/outer radii BlackHole.__init__ hands to ParticleAcceleration
    # (eventHorizonRadius*1.2 .. eventHorizonRadius*Ring_Size), and the same
    # tilt BlackHole.draw applies - keeps the shader's lensed disk image
    # aligned with where the real particle disk is actually drawn.
    ring_offset_deg = bh_settings["Rings"].get("BlackHole_RingRotationOffset", 90)
    disk_inner = event_horizon_radius * 1.2
    disk_outer = event_horizon_radius * bh_settings["Rings"]["Ring_Size"]
    # Tight radius used ONLY to normalize diskShade's color/alpha ramp (see
    # its comment) - deliberately much smaller than disk_outer so the full
    # white-core-to-red-rim color transition plays out over a visually
    # contained area instead of the first few percent of the true ~10x
    # disk_outer range, and so the glow doesn't cover most of the screen.
    disk_color_outer = event_horizon_radius * 3.0

    # Snapshot this frame's actual camera transform (already applied via
    # gluLookAt by the time runSetup calls us) BEFORE touching the matrix
    # stacks below - this is what the shader needs to unproject pixels
    # back into world space.
    projection = np.array(glGetFloatv(GL_PROJECTION_MATRIX), dtype=np.float64).reshape(4, 4)
    modelview = np.array(glGetFloatv(GL_MODELVIEW_MATRIX), dtype=np.float64).reshape(4, 4)
    try:
      # NOTE on layout: PyOpenGL's glGetFloatv(..._MATRIX) reshape already
      # matches what glUniformMatrix4fv(transpose=GL_FALSE) expects back,
      # so inverting this array directly and re-uploading it the same way
      # round-trips to the correct inverse transform - no manual
      # transposing needed (verified algebraically: OpenGL's matrix, as an
      # operator on column vectors, is the transpose of this numpy array;
      # inverting that transpose is the transpose of numpy.linalg.inv of
      # the array itself, which is exactly what re-uploading the raw
      # inverse the same way as the original produces).
      inv_projection = np.linalg.inv(projection).astype(np.float32)
      inv_modelview = np.linalg.inv(modelview).astype(np.float32)
    except np.linalg.LinAlgError:
      # Degenerate matrix (shouldn't happen with gluPerspective/gluLookAt,
      # but be defensive) - skip this frame's lensing pass rather than feed
      # garbage into the shader.
      return False

    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()

    glDisable(GL_DEPTH_TEST)
    glDepthMask(GL_FALSE)

    glUseProgram(self.program)
    glUniformMatrix4fv(self.uniforms["uInvProjection"], 1, GL_FALSE, inv_projection)
    glUniformMatrix4fv(self.uniforms["uInvModelview"], 1, GL_FALSE, inv_modelview)
    glUniform3f(self.uniforms["uCameraPos"], float(cameraPosition[0]), float(cameraPosition[1]), float(cameraPosition[2]))
    glUniform3f(self.uniforms["uBlackHolePos"], float(bh_pos[0]), float(bh_pos[1]), float(bh_pos[2]))
    glUniform1f(self.uniforms["uEventHorizonRadius"], float(event_horizon_radius))
    glUniform1f(self.uniforms["uBendStrength"], float(settings.get("Bend_Strength", 2.0)))
    glUniform1i(self.uniforms["uRayMarchSteps"], int(settings.get("Ray_March_Steps", 96)))
    glUniform1f(self.uniforms["uMaxDistance"], float(settings.get("Max_Distance", 900.0)))
    glUniform2f(self.uniforms["uViewport"], float(max(screenSize[0], 1)), float(max(screenSize[1], 1)))
    # -2x, not -1x: BlackHole.draw() applies the tilt rotation twice (once
    # before the sphere, again before the particle ring), so the real
    # particle disk sits at 2x ring_offset_deg - see toDiskLocal's comment.
    glUniform1f(self.uniforms["uRingTiltRad"], math.radians(-2.0 * float(ring_offset_deg)))
    glUniform1f(self.uniforms["uDiskInner"], float(disk_inner))
    glUniform1f(self.uniforms["uDiskOuter"], float(disk_outer))
    glUniform1f(self.uniforms["uDiskColorOuter"], float(disk_color_outer))
    glUniform1f(self.uniforms["uDiskOpacity"], float(settings.get("Disk_Lensing_Opacity", 4.0)))

    glBegin(GL_QUADS)
    glVertex2f(-1.0, -1.0)
    glVertex2f(1.0, -1.0)
    glVertex2f(1.0, 1.0)
    glVertex2f(-1.0, 1.0)
    glEnd()

    # Critical: unbind the shader program, or every subsequent glBegin/glEnd
    # fixed-function draw this frame (starfield fallback skip aside, the
    # spacetime grid / black hole sphere / accretion disk all still use the
    # fixed-function pipeline) would be run through this fragment shader too.
    glUseProgram(0)

    glDepthMask(GL_TRUE)
    glEnable(GL_DEPTH_TEST)

    glMatrixMode(GL_MODELVIEW)
    glPopMatrix()
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)

    return True

class Initalize:
  def __init__(self, screenSize=(512, 512)):
    cameraSettings = AppSettings["Camera_Settings"]
    displaySettings = AppSettings["Display_Settings"]
    
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1) 
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, displaySettings["Color_Accuracy"])
    
    flags = DOUBLEBUF | OPENGL
    if not displaySettings["Set_Screen_Size"]:
      info = pygame.display.Info()
      target_res = (info.current_w, info.current_h)
      
      flags |= RESIZABLE
    else:
      target_res = screenSize

    self.flags = flags
    self.screen = pygame.display.set_mode(target_res, flags)

    # Sanity check that shaders are even usable on this driver before the
    # GravitationalLensing class tries to compile one - printed once at
    # startup purely for diagnostics (e.g. if lensing silently falls back
    # to the CPU starfield, this line tells you why).
    try:
      gl_version = glGetString(GL_VERSION)
      glsl_version = glGetString(GL_SHADING_LANGUAGE_VERSION)
      gl_version = gl_version.decode() if isinstance(gl_version, bytes) else gl_version
      glsl_version = glsl_version.decode() if isinstance(glsl_version, bytes) else glsl_version
      print(f"[GL] Version: {gl_version} | GLSL: {glsl_version}")
    except Exception as e:
      print(f"[GL] Could not query GL/GLSL version: {e}")

    info = pygame.display.Info()
    self.screenSize = [info.current_w, info.current_h]

    glViewport(0, 0, self.screenSize[0], self.screenSize[1])
    
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    
    aspect_ratio = self.screenSize[0] / max(self.screenSize[1], 1)
    gluPerspective(cameraSettings["Camera_FOV"], aspect_ratio, 0.1, 2000.0) 
    
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    
    cam_offset = cameraSettings.get("Camera_Offset", [0.0, 0.0, -100.0])
    glTranslatef(*cam_offset)

    # Slightly brighter than pure black (was 0.01/0.01/0.02) so the pure-black
    # BlackHole sphere (self.color = [0,0,0,1]) has something to contrast
    # against when the lensing shader is unavailable/disabled and this clear
    # color is what's actually visible - still reads as near-black/space-like.
    # GravitationalLensing.FRAGMENT_SRC's escaped-ray background is tinted to
    # match this same value, since with lensing enabled (the default) that
    # shader's fullscreen quad overwrites every pixel of this clear color.
    glClearColor(0.02, 0.02, 0.04, 1.0)

    glEnable(GL_BLEND)
    glEnable(GL_LINE_SMOOTH)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_POLYGON_OFFSET_FILL)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glHint(GL_LINE_SMOOTH_HINT, GL_NICEST if displaySettings["Prioritize_Quality"] else GL_FASTEST)
    glPolygonOffset(1.0, 1.0)
    
    self.running = True
    self.clock = pygame.time.Clock()
    self.cameraPosition = cam_offset.copy()
    self.mouseRotation = [0.0, 0.0]
    self.mouseSensitivity = cameraSettings["Camera_Rotation_Sensitivity"]
    self.touches = {}
    self.prev_dist = 0

  def handleResize(self, width, height):
    """Re-syncs the GL drawable and glViewport/gluPerspective (and
    self.screenSize) to the window's actual size. pygame's OPENGL Surface
    doesn't automatically track a native window resize - self.screen stays
    bound to the drawable created at startup until set_mode() is called
    again, so re-calling it here is what actually grows the GL backbuffer;
    without it, glViewport just re-clips the same old-sized buffer no
    matter what numbers it's given, which is why maximizing left the
    rendered scene pinned at its original size while only the window
    chrome around it grew."""
    cameraSettings = AppSettings["Camera_Settings"]
    width, height = max(width, 1), max(height, 1)

    self.screen = pygame.display.set_mode((width, height), self.flags)
    self.screenSize = [width, height]
    glViewport(0, 0, width, height)

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(cameraSettings["Camera_FOV"], width / height, 0.1, 2000.0)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()

  def checkInput(self):
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
          self.running = False

        if event.type == pygame.VIDEORESIZE:
          self.handleResize(event.w, event.h)

        if event.type == pygame.FINGERDOWN:
          self.touches[event.finger_id] = [event.x, event.y]
        elif event.type == pygame.FINGERMOTION:
          if event.finger_id in self.touches:
            self.touches[event.finger_id] = [event.x, event.y]
        elif event.type == pygame.FINGERUP:
          if event.finger_id in self.touches:
            del self.touches[event.finger_id]
      
    if AppSettings["Camera_Settings"]["Enable_Camera_Movement"]:
      self.yaw = math.radians(self.mouseRotation[1])
      self.pitch = math.radians(self.mouseRotation[0]) 
      
      forward_x = -math.sin(self.yaw) * math.cos(self.pitch)
      forward_y = math.sin(self.pitch)
      forward_z = math.cos(self.yaw) * math.cos(self.pitch)
      
      right_x = math.cos(self.yaw)
      right_z = math.sin(self.yaw)
      
      keys = pygame.key.get_pressed()
      move_x, move_y, move_z = 0, 0, 0 
      speed = AppSettings["Camera_Settings"]["Camera_Speed"]
      
      if not AppSettings["Camera_Settings"]["Center_Focused"]:
        if keys[pygame.K_w]:
          move_x += forward_x
          move_y += forward_y
          move_z += forward_z 
          
        if keys[pygame.K_s]:
          move_x -= forward_x
          move_y -= forward_y
          move_z -= forward_z
          
        if keys[pygame.K_a]:
          move_x -= right_x
          move_z -= right_z
          
        if keys[pygame.K_d]:
          move_x += right_x
          move_z += right_z
      else:
        if keys[pygame.K_w]: move_z += 1 
        if keys[pygame.K_s]: move_z -= 1
      
      cos_pitch = math.cos(self.pitch)
      sin_pitch = math.sin(self.pitch)
      cos_yaw   = math.cos(self.yaw)
      sin_yaw   = math.sin(self.yaw)
      
      if not AppSettings["Camera_Settings"]["Center_Focused"]:
        magnitude = math.sqrt(move_x ** 2 + move_y ** 2 + move_z ** 2)
        if magnitude > 0:
          self.cameraPosition[0] += (move_x / magnitude) * speed
          self.cameraPosition[1] += (move_y / magnitude) * speed 
          self.cameraPosition[2] += (move_z / magnitude) * speed
      else:
        radius = math.sqrt(self.cameraPosition[0]**2 + self.cameraPosition[1]**2 + self.cameraPosition[2]**2)
        new_radius = max(0.5, radius - (move_z * speed))
        
        self.cameraPosition[0] = new_radius * -sin_yaw * cos_pitch
        self.cameraPosition[1] = new_radius * sin_pitch
        self.cameraPosition[2] = new_radius * cos_yaw * cos_pitch
      
      mouse_buttons = pygame.mouse.get_pressed()
      if mouse_buttons[0]:
        rel_x, rel_y = pygame.mouse.get_rel()
        
        self.mouseRotation[0] += rel_y * self.mouseSensitivity
        self.mouseRotation[1] += rel_x * self.mouseSensitivity
        
        pygame.event.set_grab(True)
        pygame.mouse.set_visible(False)
      else:
        pygame.mouse.get_rel()
        pygame.mouse.set_visible(True)
        pygame.event.set_grab(False)
      
      finger_count = len(self.touches)

      if finger_count == 2:
        ids = list(self.touches.keys())
        p1 = self.touches[ids[0]]
        p2 = self.touches[ids[1]]
        current_dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if self.prev_dist > 0:
          zoom_delta = current_dist - self.prev_dist
          self.cameraPosition[2] += zoom_delta * 200.0
          glLoadIdentity()
          glTranslatef(*self.cameraPosition)
        self.prev_dist = current_dist
      else:
        self.prev_dist = 0
  
  def SortObjects(self):
    self.PanelSettings = BlackHoleControls()
    self.SpaceTimeSimulation = Floor()
    self.BlackHoleSimulation = BlackHole()
    self.StarfieldSimulation = Starfield()
    self.LensingSimulation = GravitationalLensing()

  def runSetup(self):
    self.SortObjects()

    while self.running:
      AppSettings.update(self.PanelSettings.update())

      self.checkInput()

      # Polled as a fallback alongside the VIDEORESIZE handler in checkInput:
      # OS-triggered size changes (maximizing, Windows snap) don't reliably
      # deliver a VIDEORESIZE event for every OPENGL/SDL2 window on every
      # platform. Reads the actual native window size via
      # pygame.display.get_window_size() rather than self.screen.get_size() -
      # that Surface is exactly what handleResize's set_mode() call refreshes,
      # so comparing against it would never observe a pending resize.
      current_size = pygame.display.get_window_size()
      if list(current_size) != self.screenSize:
        self.handleResize(*current_size)

      glLoadIdentity()
      px, py, pz = self.cameraPosition
      
      if AppSettings["Camera_Settings"]["Center_Focused"]:
        gluLookAt(px, py, pz,  0, 0, 0,  0, 1, 0)
      else:
        look_x = -math.sin(self.yaw) * math.cos(self.pitch)
        look_y = math.sin(self.pitch)
        look_z = math.cos(self.yaw) * math.cos(self.pitch)
        
        gluLookAt(px, py, pz,  px + look_x, py + look_y, pz + look_z,  0, 1, 0)
      
      global glCameraPosition
      glCameraPosition = self.cameraPosition
      
      glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

      # The lensing pass draws its own procedural starfield (bent around the
      # black hole) as an opaque fullscreen background layer; if it actually
      # rendered this frame, the flat CPU Starfield underneath would be
      # entirely covered anyway, so skip that draw call. If lensing is
      # unavailable (shader failed to compile) or disabled, fall back to the
      # original CPU starfield exactly as before.
      # Must pass self.screenSize here, NOT an independently-queried size
      # (e.g. self.screen.get_size()) - the shader's gl_FragCoord/uViewport
      # divide has to match the exact dimensions glViewport was actually
      # called with (see handleResize), or the two disagree on where NDC
      # (0,0) sits on screen and the shader's ray-marched black hole renders
      # offset from the real mesh instead of directly behind it.
      lensing_rendered = self.LensingSimulation.draw(self.screenSize, self.cameraPosition)

      if not lensing_rendered and AppSettings.get("Starfield_Settings", {}).get("Enable_Starfield", True):
        self.StarfieldSimulation.draw()

      self.SpaceTimeSimulation.drawWarpedSpacetime()

      glPushMatrix()
      self.BlackHoleSimulation.draw()
      glPopMatrix()

      pygame.display.flip()
      self.clock.tick(AppSettings["Display_Settings"]["FPS"])

      self.frameCount = getattr(self, "frameCount", 0) + 1
      if self.frameCount % 60 == 0:
        print(f"[FPS] {self.clock.get_fps():.1f}")

Initalize(AppSettings["Display_Settings"]["Screen_Size"]).runSetup()