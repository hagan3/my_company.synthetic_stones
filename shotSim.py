"""This simulation tests curling rock velocities and advanced friction physics with pymunk
physics simulation and visualiztion with pygame
"""

import sys
import pygame
import pymunk
import pymunk.pygame_util
import math
import numpy as np
import pandas as pd
import random
import copy
import os
import shutil
import subprocess
import matplotlib
matplotlib.use("TkAgg")  # Switch to the TkAgg interactive backend
import matplotlib.pyplot as plt





ball_positions = []
last_shot_path = []  # define globally
num_future_simulations = 10
future_paths = []
ellipse_scale = 1.0
scale_increment = 0.003


def draw_collision(arbiter, space, data):
    for c in arbiter.contact_point_set.points:
        r = max(3, abs(c.distance * 5))
        r = int(r)

        p = pymunk.pygame_util.to_pygame(c.point_a, data["surface"])
        pygame.draw.circle(data["surface"], pygame.Color("black"), p, r, 1)


def main(_velocity=None):
    global last_shot_path
    # Define coordinate system, cartesian origin in bottom left corner
    sheet_length = 30.53  # m (release to end of buffer zone)
    sheet_width = 4.8  # m
    scale_factor = 1000 / sheet_length  # px/mb
    print("scale factor: ", scale_factor, "x_width: ", sheet_width * scale_factor)
    pygame.init()
    screen = pygame.display.set_mode((int(sheet_width * scale_factor), 1000))
    clock = pygame.time.Clock()
    running = True
    time_data = []
    fx_data = []
    vx_data = []
    fy_data = []
    vy_data = []
    omega_data = []
    torque_data = []

    frame_count = 0
    frame_count = 0

    # Load the background image
    background_image = pygame.image.load('./full-white-pygame-background.jpg')
    screen.blit(background_image, (0, 0))

    # Physics stuff
    space = pymunk.Space()
    space.gravity = (0.0, 0.0)

    # Rock Constants
    rock_mass = 19.96  # kg
    rock_radius = 0.001 * 130 / 2  # m
    rock_outer_radius = 0.1525  # m
    rock_band_width = 0.003  # m
    rock_inertia = 0.5 * rock_mass * rock_outer_radius ** 2
    pebble_density = 50000  # m^-2s
    j = int(2 * math.pi * pebble_density * rock_radius * rock_band_width)
    init_y_velocity = 6.6  # m/s
    init_x_velocity = -0.085  # m/s
    init_angular_velocity = -0.5  # rad/s
    j = 120  # simplicity assumption
    f = rock_mass * 9.81 / j
    base_friction_coefficient = 0.008  # m^1/2 s^-1/2
    A = 10  # front back friction magnification factor
    dt = 1.0 / 30 # 30 fps. also simulation timestep
    angular_fx_factor = 20

    delta = 2 * math.pi / j
    print('delta:', delta)
    print('J:', j)
    print('F:', round(f, 2))

    balls = []
    team_turn = 0  # 0 for team 1, 1 for team 2
    team_balls = [0, 0]  # Count of balls for each team

    ch = space.add_collision_handler(0, 0)
    ch.data["surface"] = screen
    ch.post_solve = draw_collision

    empty_export_directory()


    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                df = pd.DataFrame(ball_positions, columns=['x', 'y', 'team'])
                df.to_csv("ball_positions.csv", index=False)
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                df = pd.DataFrame(ball_positions, columns=['x', 'y', 'team'])
                df.to_csv("ball_positions.csv", index=False)

                # stitch_video()

                # After simulation, normalize all data to the same scale
                all_data = [fx_data, vx_data, fy_data, vy_data, omega_data, torque_data]
                max_abs_val = max(max(abs(val) for val in series) for series in all_data if series)
                if max_abs_val == 0:
                    max_abs_val = 1  # Avoid division by zero

                scaled_data = [[v / max_abs_val for v in series] for series in all_data]

                # Plot
                plt.figure()
                plt.plot(time_data, scaled_data[0], label="f\_x" )
                plt.plot(time_data, scaled_data[1], label="v\_x")
                plt.plot(time_data, scaled_data[2], label="F_y")
                plt.plot(time_data, scaled_data[3], label="v_y")
                plt.plot(time_data, scaled_data[4], label="ang_vel")
                plt.plot(time_data, scaled_data[5], label="torque")
                plt.xlabel("time(s)")
                plt.ylabel("scaled values")
                plt.legend()
                fig, ax = plt.subplots()
                ax.plot([1, 2, 3], [4, 5, 6])
                plt.show()  # Now this should display a window if Tk is available

                running = False

            elif event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                pygame.image.save(screen, "contact_with_friction.png")
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_w:
                init_y_velocity += 0.1
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_s:
                init_y_velocity -= 0.1
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_d:
                init_x_velocity += 0.03
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_a:
                init_x_velocity -= 0.03
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_e:
                init_angular_velocity -= 0.1
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                init_angular_velocity += 0.1
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_b:
                last_shot_path = []
                if team_balls[team_turn] < 8:
                    inertia = pymunk.moment_for_circle(rock_mass, 0, rock_outer_radius, (0, 0))
                    body = pymunk.Body(rock_mass, inertia)
                    body.position = 2.4, 0  # m (centre, bottom)
                    body.velocity = (init_x_velocity, init_y_velocity)
                    angular_velocity = init_angular_velocity

                    shape = pymunk.Circle(body, rock_outer_radius, (0, 0))
                    shape.friction = 0  # Set friction to 0 as friction applied manually
                    space.add(body, shape)
                    balls.append((shape, team_turn))
                    team_balls[team_turn] += 1
                    team_turn = 1 - team_turn  # Switch turn

        balls_to_remove = []
        all_stopped = True
        for ball, team in balls:
            if ball.body.position.y < 0 or ball.body.position.y > 1000 or ball.body.position.x < 0 or ball.body.position.x > 600:
                balls_to_remove.append((ball, team))

            x_velocity = ball.body.velocity[0]
            y_velocity = ball.body.velocity[1]
            ball_positions.append((ball.body.position.x, ball.body.position.y, team))
            last_shot_path.append((ball.body.position.x, ball.body.position.y))

            F_x = 0
            F_y = 0
            torque = 0
            f_x_front = 0
            f_x_rear = 0

            # Calculate friction forces (front and rear summation per pebble)
            friction_randomness = random.uniform(-0.002, 0.002)
            for q in range(1, j + 1):
                theta = q * delta
                gamma = math.tan(-1 * (angular_velocity * rock_radius * math.sin(theta)) / (y_velocity + init_angular_velocity * rock_radius * math.cos(theta)))
                point_relative_velocity = math.sqrt((y_velocity ** 2 + y_velocity * angular_velocity * rock_radius * math.cos(theta)) + (rock_radius * angular_velocity) ** 2)
                point_front_friction = (base_friction_coefficient * math.sqrt(point_relative_velocity))+friction_randomness
                point_rear_friction = point_front_friction * A
                if q < j / 2:
                    F_x += point_front_friction * f * math.sin(gamma)
                    f_x_front += point_front_friction * f * math.sin(gamma)
                    F_y += (-1) * point_front_friction * f * math.cos(gamma)
                    torque -= rock_radius * point_front_friction * f * math.cos(gamma - theta)
                    # print('vy', y_velocity, 'q', q, 'theta: ', theta, "gamma: ", gamma, "point_relative_velocity:",
                    #       point_relative_velocity, "point_front_friction", point_front_friction, "f_y_addition:",
                    #       (-1) * point_front_friction * f * math.cos(gamma))

                if q > j / 2:
                    F_x -= point_rear_friction * f * math.sin(gamma)
                    f_x_rear -= point_rear_friction * f * math.sin(gamma)
                    F_y += (-1) * point_rear_friction * f * math.cos(gamma)
                    torque -= rock_radius * point_rear_friction * f * math.cos(gamma - theta)

            if y_velocity > 0.1:
                ball.body.apply_force_at_local_point((5 * F_x, F_y), (0, 0))
                # ball.body.apply_force_at_local_point((0, F_y), (0, 0))
            if y_velocity < 0.1:
                ball.body.velocity = (0, 0)
                angular_velocity = 0

            print("F_X",F_x, 'v_x:', x_velocity,"omega", angular_velocity,"torque", torque)

            if abs(angular_velocity) >= 0.009:
                angular_velocity -= (1 / 60) * (torque / rock_inertia)
            if abs(angular_velocity) < 0.008:
                angular_velocity = 0

            # For each ball, store instantaneous values
            fx_data.append(F_x)
            vx_data.append(x_velocity)
            fy_data.append(F_y)
            vy_data.append(y_velocity)
            omega_data.append(angular_velocity)
            torque_data.append(torque)
            time_data.append(frame_count * dt)

            frame_count += 1

        for ball, team in balls_to_remove:
            space.remove(ball, ball.body)
            balls.remove((ball, team))
        for x in range(1):
            space.step(dt)


        # Draw stuff, including curlng rink background image and initial shot conditions
        screen.blit(background_image, (0, 0))
        font = pygame.font.Font(None, 20)
        text = font.render("v_x: " + str(round(init_x_velocity, 2)) + " v_y: " + str(round(init_y_velocity, 2)) + " w: " + str(init_angular_velocity), True, pygame.Color("black"))
        screen.blit(text, (5, 950))
        if len(last_shot_path) > 1:
            scaled_points = []
            for px, py in last_shot_path:
                sx, sy = pymunk_to_pygame(pymunk.Vec2d(px, py), scale_factor)
                scaled_points.append((sx, 1000 - sy))
            # Draw a continuous line
            pygame.draw.lines(screen, pygame.Color("red"), False, scaled_points, 2)

        draw_forecast_oval(screen)
        clock.tick(30)
        #scale coordinates to pygame canvas, flip y-  coordinates and draw rocks
        for ball, team in balls:
            x, y = pymunk_to_pygame(ball.body.position, scale_factor)
            game_y = 1000 - y
            color = (255, 0, 0)if team == 0 else (0, 0, 255)
            pygame.draw.circle(screen, color, (x, game_y), int(rock_outer_radius * scale_factor))
            pygame.display.flip()

        record_frame(screen, frame_count)
        frame_count += 1

def pymunk_to_pygame(p, PPM):
    return int(p.x * PPM), int(p.y * PPM)

def draw_forecast_oval(screen):
    global ellipse_scale
    ellipse_scale -= scale_increment

    # Convert meters to pixels
    px, py = pymunk_to_pygame(pymunk.Vec2d(2.48, 26.22), 32.75466)

    oval_surface = pygame.Surface((400, 400), pygame.SRCALPHA).convert_alpha()
    color = (255, 0, 0, 120)
    width = int(30 * ellipse_scale)
    height = int(90 * ellipse_scale)
    if width < 10:
        width = 10
    if height < 10:
        height = 10

    pygame.draw.ellipse(oval_surface, color, (200 - width // 2, 200 - height // 2, width, height))
    rotated_surface = pygame.transform.rotate(oval_surface, -10)

    # Flip the y-axis if your setup requires it
    rect = rotated_surface.get_rect(center=(px, 1000 - py))
    screen.blit(rotated_surface, rect)


def record_frame(screen, frame_count):
    # Ensure the folder exists
    if not os.path.exists('export_frames'):
        os.makedirs('export_frames')

    rgb_surface = pygame.Surface(screen.get_size(), 0, 24)
    rgb_surface.blit(screen, (0, 0))
    filename = f'export_frames/frame_{frame_count}.png'
    pygame.image.save(rgb_surface, filename)


def empty_export_directory():
    folder = 'export_frames'
    if os.path.exists(folder):
        for filename in os.listdir(folder):
            file_path = os.path.join(folder, filename)
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.remove(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)


def stitch_video():
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate", "30",
        "-i", "export_frames/frame_%d.png",
        "-vf", "scale=2*trunc(iw/2):2*trunc(ih/2)",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "recording.mp4"
    ]
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    sys.exit(main())
