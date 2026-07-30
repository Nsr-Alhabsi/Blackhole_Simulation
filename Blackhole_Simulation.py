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

    self.screen = pygame.display.set_mode(target_res, flags)
    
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
  
  def checkInput(self):
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
          self.running = False
        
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
    
  def runSetup(self):
    self.SortObjects()
    
    while self.running:
      AppSettings.update(self.PanelSettings.update())
      
      self.checkInput()
      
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
      
      self.SpaceTimeSimulation.drawWarpedSpacetime()
      
      glPushMatrix()
      self.BlackHoleSimulation.draw()
      glPopMatrix()
      
      pygame.display.flip()
      self.clock.tick(AppSettings["Display_Settings"]["FPS"])

Initalize(AppSettings["Display_Settings"]["Screen_Size"]).runSetup()