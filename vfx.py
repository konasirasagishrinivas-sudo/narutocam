"""
VFX rendering functions for Naruto jutsu effects.
All drawing functions take frame, center/position, and radius parameters.
Uses advanced procedural animation and alpha blending for premium visuals.
"""

import cv2
import numpy as np
import time
import random

def draw_rasengan(frame, center, radius):
    """Renders a premium swirling celestial rasengan sphere with particle rings and a bright core."""
    if center is None:
        return frame
    
    h, w = frame.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    r = int(radius)
    if r <= 0:
        return frame
        
    overlay = frame.copy()
    
    # 1. Outer cyan aura glow
    cv2.circle(overlay, (cx, cy), int(r * 1.35), (255, 220, 150), -1)
    # 2. Main energy sphere body
    cv2.circle(overlay, (cx, cy), int(r * 1.1), (255, 180, 80), -1)
    # 3. Inner dense energy sphere
    cv2.circle(overlay, (cx, cy), int(r * 0.8), (255, 130, 40), -1)
    
    # Blend the energy sphere layers
    frame = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)
    
    # 4. Swirling energy rings/spirals
    t = time.time()
    overlay_spirals = frame.copy()
    
    # Draw multiple spiraling particle strands
    num_strands = 8
    particles_per_strand = 15
    for i in range(num_strands):
        angle_offset = i * (2 * np.pi / num_strands)
        for j in range(particles_per_strand):
            # Procedural spiral math
            fraction = j / particles_per_strand
            angle = t * 12.0 + angle_offset + (fraction * 2.5 * np.pi)
            dist = fraction * r * 1.15
            
            px = int(cx + np.cos(angle) * dist)
            py = int(cy + np.sin(angle) * dist)
            
            if 0 <= px < w and 0 <= py < h:
                p_size = max(2, int(r * 0.08 * (1.0 - fraction * 0.5)))
                # Alternating colors between cyan and white
                color = (255, 255, 255) if j % 2 == 0 else (255, 230, 180)
                cv2.circle(overlay_spirals, (px, py), p_size, color, -1)
                # Outer glow for the swirl particles
                cv2.circle(overlay_spirals, (px, py), p_size + 2, (255, 160, 50), 1)

    frame = cv2.addWeighted(overlay_spirals, 0.75, frame, 0.25, 0)
    
    # 5. Core white hot center
    cv2.circle(frame, (cx, cy), int(r * 0.35), (255, 255, 255), -1)
    cv2.circle(frame, (cx, cy), int(r * 0.35) + 3, (255, 240, 200), 2)
    return frame


def draw_chidori(frame, center, radius):
    """Renders a premium electric Chidori sphere with neon-glowing lightning arcs."""
    if center is None:
        return frame
        
    h, w = frame.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    r = int(radius)
    if r <= 0:
        return frame
        
    overlay = frame.copy()
    
    # 1. Electric blue core glow
    cv2.circle(overlay, (cx, cy), int(r * 1.15), (255, 120, 20), -1)
    cv2.circle(overlay, (cx, cy), int(r * 0.8), (255, 220, 100), -1)
    frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
    
    # 2. Procedural Lightning Bolt Arcs
    num_bolts = 14
    for _ in range(num_bolts):
        points = [(cx, cy)]
        # Pick a random direction for each bolt
        angle = random.uniform(0, 2 * np.pi)
        seg_length = r / 5.0
        
        current_x, current_y = cx, cy
        for i in range(5):
            # Step in the general outward direction with random deviation
            deviation = random.uniform(-0.6, 0.6)
            next_x = int(current_x + np.cos(angle + deviation) * seg_length)
            next_y = int(current_y + np.sin(angle + deviation) * seg_length)
            
            points.append((next_x, next_y))
            current_x, current_y = next_x, next_y
            
        # Draw neon-glow effect for lightning
        # Thick outer blue line, then thin inner white line
        for i in range(len(points) - 1):
            p1, p2 = points[i], points[i+1]
            # Cyan glow
            cv2.line(frame, p1, p2, (255, 180, 50), random.randint(4, 7), cv2.LINE_AA)
            # White core
            cv2.line(frame, p1, p2, (255, 255, 255), random.randint(1, 2), cv2.LINE_AA)
            
    # 3. Bright plasma core
    cv2.circle(frame, (cx, cy), int(r * 0.25), (255, 255, 255), -1)
    cv2.circle(frame, (cx, cy), int(r * 0.25) + 4, (255, 200, 100), 2)
    return frame


def draw_fireball(frame, center, radius):
    """Renders a premium fireball / flamethrower effect projecting outward from the mouth coordinates."""
    if center is None:
        return frame
        
    h, w = frame.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    r = int(radius * 1.7)
    if r <= 0:
        return frame
        
    # We simulate a dynamic flowing particle stream using current time
    t = time.time()
    overlay = frame.copy()
    
    # Background heat distortion effect (represented by a soft orange radial wash)
    cv2.circle(overlay, (cx, cy), int(r * 1.4), (0, 75, 255), -1)
    frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)
    
    overlay_particles = frame.copy()
    num_particles = 32
    
    for i in range(num_particles):
        # We seed each particle with its index to create a stable but shifting flow
        seed = i
        # Flow particles move down/outwards in a cone
        flow_progress = ((t * 2.2 + seed * 0.08) % 1.0)
        
        # Spread angle (cone pointing downwards/forwards)
        angle = (np.pi / 2) + random.uniform(-0.6, 0.6)  # pointing generally down
        dist = flow_progress * r * 1.5
        
        # Calculate particle position
        px = int(cx + np.cos(angle) * dist)
        py = int(cy + np.sin(angle) * dist)
        
        if 0 <= px < w and 0 <= py < h:
            # Particle size grows, then shrinks at the tail
            p_size = int(r * 0.25 * np.sin(flow_progress * np.pi))
            p_size = max(3, p_size)
            
            # Color shifts from bright yellow/white -> orange -> deep red as it travels
            if flow_progress < 0.25:
                color = (200, 255, 255) # Yellow-white core
            elif flow_progress < 0.6:
                color = (0, 160, 255)   # Vibrant orange
            else:
                color = (0, 50, 220)    # Deep red/crimson
                
            cv2.circle(overlay_particles, (px, py), p_size, color, -1)
            # Add a soft heat aura to the particle
            cv2.circle(overlay_particles, (px, py), int(p_size * 1.4), (0, 100, 255), -1)

    frame = cv2.addWeighted(overlay_particles, 0.65, frame, 0.35, 0)
    return frame


def draw_amaterasu(frame, left_eye, right_eye, radius):
    """Renders the legendary black flames of Amaterasu rising procedurally from the eyes."""
    h, w = frame.shape[:2]
    r = int(radius * 0.4)
    if r <= 0:
        return frame
        
    t = time.time()
    overlay = frame.copy()
    
    # We apply the effect to both eyes
    for eye in [left_eye, right_eye]:
        if not eye:
            continue
        cx, cy = int(eye[0]), int(eye[1])
        
        # 1. Dark purple glowing iris outline
        cv2.circle(overlay, (cx, cy), int(r * 1.2), (100, 0, 80), -1)
        cv2.circle(overlay, (cx, cy), int(r * 0.8), (0, 0, 0), -1)
        
        # 2. Rising black flames
        num_flames = 12
        for i in range(num_flames):
            seed = i
            progress = ((t * 1.8 + seed * 0.15) % 1.0)
            
            # Flame particles rise upward with a slight wiggle
            angle = -np.pi/2 + np.sin(t * 8.0 + seed) * 0.4
            dist = progress * r * 2.2
            
            px = int(cx + np.cos(angle) * dist)
            py = int(cy + np.sin(angle) * dist)
            
            if 0 <= px < w and 0 <= py < h:
                # Black flames shrink as they rise
                f_size = int(r * 0.45 * (1.0 - progress))
                f_size = max(2, f_size)
                
                # Dark purple outer border (glow)
                cv2.circle(overlay, (px, py), f_size + 3, (80, 0, 50), -1)
                # Pure black flame center
                cv2.circle(overlay, (px, py), f_size, (15, 10, 15), -1)
                
    frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)
    return frame


def draw_wood_release(frame, center, radius):
    """Renders premium organic growing wood vines with branching leaf nodes."""
    if center is None:
        return frame
        
    h, w = frame.shape[:2]
    cx, cy = int(center[0]), int(center[1])
    r = int(radius)
    if r <= 0:
        return frame
        
    t = time.time()
    
    # Draw 5 primary branching wooden trunks
    num_branches = 5
    for i in range(num_branches):
        angle_base = (i / num_branches) * 2 * np.pi + np.sin(t * 2.0) * 0.1
        
        # We trace the wood trunk path with small segments to create a rough, curved vine
        points = [(cx, cy)]
        curr_x, curr_y = cx, cy
        steps = 6
        
        for s in range(steps):
            fraction = (s + 1) / steps
            # Add organic bending curvature
            curve = np.sin(t * 3.0 + fraction * np.pi) * 0.25
            dist = fraction * r * 1.1
            
            next_x = int(cx + np.cos(angle_base + curve) * dist)
            next_y = int(cy + np.sin(angle_base + curve) * dist)
            points.append((next_x, next_y))
            curr_x, curr_y = next_x, next_y
            
        # Draw wooden vine with a thick shadow and wood texture lines
        for k in range(len(points) - 1):
            p1, p2 = points[k], points[k+1]
            thick = int(14 * (1.0 - k/len(points) * 0.6))
            thick = max(3, thick)
            
            # Dark brown outline shadow
            cv2.line(frame, p1, p2, (10, 35, 70), thick + 3, cv2.LINE_AA)
            # Warm wood brown body
            cv2.line(frame, p1, p2, (19, 69, 139), thick, cv2.LINE_AA)
            # Lighter brown grain line
            cv2.line(frame, p1, p2, (40, 95, 175), max(1, thick // 3), cv2.LINE_AA)
            
        # Draw green leaf nodes at the tips
        end_p = points[-1]
        if 0 <= end_p[0] < w and 0 <= end_p[1] < h:
            # Draw leaf cluster
            cv2.circle(frame, end_p, 8, (34, 139, 34), -1) # Forest Green
            cv2.circle(frame, (end_p[0] - 6, end_p[1] - 4), 6, (50, 205, 50), -1) # Lime Green
            cv2.circle(frame, (end_p[0] + 6, end_p[1] + 2), 5, (34, 110, 34), -1) # Darker Green
            
    return frame


def draw_ice_shards(frame, face_center, radius):
    """Renders premium crystalline ice shards orbiting around the face with cyan transparency."""
    if face_center is None:
        return frame
        
    h, w = frame.shape[:2]
    cx, cy = int(face_center[0]), int(face_center[1])
    r = int(radius * 1.45)
    if r <= 0:
        return frame
        
    t = time.time()
    overlay = frame.copy()
    
    # 4 rotating diamond ice shards
    num_shards = 4
    for i in range(num_shards):
        # Orbit math
        orbit_angle = t * 3.5 + (i * np.pi / 2)
        shard_cx = int(cx + np.cos(orbit_angle) * r)
        shard_cy = int(cy + np.sin(orbit_angle) * r)
        
        # Size of the diamond shard
        size = int(r * 0.18)
        
        # Vertices of the diamond shard, rotated dynamically
        shard_angle = t * 6.0 + i
        vertices = []
        for d in [0, np.pi/2, np.pi, 3*np.pi/2]:
            vx = int(shard_cx + np.cos(shard_angle + d) * (size if d % np.pi == 0 else size * 0.6))
            vy = int(shard_cy + np.sin(shard_angle + d) * (size if d % np.pi == 0 else size * 0.6))
            vertices.append([vx, vy])
            
        pts = np.array(vertices, np.int32)
        
        # 1. Translucent cyan crystalline fill
        cv2.fillPoly(overlay, [pts], (255, 240, 180)) # Cyan
        
    # Apply alpha blending for translucent ice look
    frame = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)
    
    # 2. Add high-contrast white crystalline borders and inner facets
    for i in range(num_shards):
        orbit_angle = t * 3.5 + (i * np.pi / 2)
        shard_cx = int(cx + np.cos(orbit_angle) * r)
        shard_cy = int(cy + np.sin(orbit_angle) * r)
        
        size = int(r * 0.18)
        shard_angle = t * 6.0 + i
        vertices = []
        for d in [0, np.pi/2, np.pi, 3*np.pi/2]:
            vx = int(shard_cx + np.cos(shard_angle + d) * (size if d % np.pi == 0 else size * 0.6))
            vy = int(shard_cy + np.sin(shard_angle + d) * (size if d % np.pi == 0 else size * 0.6))
            vertices.append((vx, vy))
            
        pts = np.array(vertices, np.int32)
        # White borders
        cv2.polylines(frame, [pts], True, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Internal ice facet line for crystalline reflection
        cv2.line(frame, vertices[0], vertices[2], (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(frame, vertices[1], vertices[3], (255, 255, 255), 1, cv2.LINE_AA)
        
    return frame
