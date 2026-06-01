#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#define WIN32_LEAN_AND_MEAN
#define VC_EXTRALEAN
#define NOGDI
#define NOUSER

#include <windows.h>

#include "raylib.h"

#define CELL_SIZE 25
#define CELLS 28
#define SCREEN_HEIGHT CELLS* CELL_SIZE
#define SCREEN_WIDTH CELLS* CELL_SIZE

void draw_grid() {
    for (int i = 1; i <= 27; i++) {
        DrawLine(CELL_SIZE * i, 0, CELL_SIZE * i, SCREEN_HEIGHT, RED);
    }

    for (int i = 1; i <= 27; i++) {
        DrawLine(0, CELL_SIZE * i, SCREEN_WIDTH, CELL_SIZE * i, RED);
    }
}

void handle_mouse_input(std::vector<std::vector<int>>* map) {
    Vector2 mouse_position = GetMousePosition();
    Vector2 mouse_cell_position = {std::floor(mouse_position.x / 25.0f),
                                   std::floor(mouse_position.y / 25.0f)};

    if (mouse_cell_position.x < 0 || mouse_cell_position.x >= CELLS ||
        mouse_cell_position.y < 0 || mouse_cell_position.y >= CELLS)
        return;
    (*map)[(int)mouse_cell_position.x][(int)mouse_cell_position.y] = 2;
    const int neighbors[8][2] = {{-1, 1}, {0, 1},   {1, 1},  {-1, 0},
                                 {1, 0},  {-1, -1}, {0, -1}, {1, -1}};
    for (auto offset : neighbors) {
        const int x = (int)mouse_cell_position.x + offset[0];
        const int y = (int)mouse_cell_position.y + offset[1];
        if (x >= 0 && x < CELLS && y >= 0 && y < CELLS)
            if ((*map)[x][y] == 0) (*map)[x][y] = 1;
    }
}

void draw_cell_colors(std::vector<std::vector<int>>* map) {
    for (int i = 0; i < CELLS; i++) {
        for (int j = 0; j < CELLS; j++) {
            if ((*map)[i][j] == 1)
                DrawRectangle(CELL_SIZE * i, CELL_SIZE * j, CELL_SIZE,
                              CELL_SIZE, GRAY);
            else if ((*map)[i][j] == 2)
                DrawRectangle(CELL_SIZE * i, CELL_SIZE * j, CELL_SIZE,
                              CELL_SIZE, WHITE);
        }
    }
}

HANDLE attach_pipe_connection() {
    HANDLE pipe = CreateFile(R"(\\.\pipe\digit-ai)", GENERIC_ALL,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (pipe == INVALID_HANDLE_VALUE) {
        std::cout << "Failed to connect to pipe\n";
        system("pause");
        exit(1);
    }

    std::cout << "Pipe connected successfully.\n";
    return pipe;
}

void handle_ai_prediction(std::vector<std::vector<int>>* map, HANDLE pipe) {
    float data[784] = {0};

    int min_x = 28, max_x = -1;
    int min_y = 28, max_y = -1;

    for (int x = 0; x < 28; x++) {
        for (int y = 0; y < 28; y++) {
            if ((*map)[x][y] != 0) {
                min_x = std::min(min_x, x);
                max_x = std::max(max_x, x);
                min_y = std::min(min_y, y);
                max_y = std::max(max_y, y);
            }
        }
    }

    if (max_x == -1) return;

    int cx = (min_x + max_x) / 2;
    int cy = (min_y + max_y) / 2;
    int offset_x = 14 - cx;
    int offset_y = 14 - cy;

    for (int x = 0; x < 28; x++) {
        for (int y = 0; y < 28; y++) {
            int nx = x + offset_x;
            int ny = y + offset_y;
            if (nx >= 0 && nx < 28 && ny >= 0 && ny < 28)
                data[ny * 28 + nx] = (*map)[x][y] / 2.0f;
        }
    }

    DWORD bytes_written = 0;
    WriteFile(pipe, data, sizeof(data), &bytes_written, NULL);
}

int main() {
    std::vector<std::vector<int>> map(CELLS, std::vector<int>(CELLS, 0));
    bool draw_mode = true;
    bool has_sent = false;

    std::cout << "Trying to initiate pipe connection...\n";
    HANDLE pipe = attach_pipe_connection();

    InitWindow(SCREEN_WIDTH, SCREEN_HEIGHT, "AI Digit Recognition");
    SetTargetFPS(240);
    while (!WindowShouldClose()) {
        BeginDrawing();

        ClearBackground(BLACK);

        if (IsMouseButtonDown(MOUSE_LEFT_BUTTON) && draw_mode)
            handle_mouse_input(&map);
        draw_cell_colors(&map);
        draw_grid();

        EndDrawing();

        if (IsKeyDown(KEY_ENTER) && !has_sent) {
            draw_mode = false;
            has_sent = true;
            handle_ai_prediction(&map, pipe);
        }

        if (IsKeyDown(KEY_TAB)) {
            draw_mode = true;
            has_sent = false;
            std::vector<std::vector<int>> new_map(CELLS,
                                                  std::vector<int>(CELLS, 0));
            map = new_map;
        }
    }
    CloseWindow();
    CloseHandle(pipe);
    std::cout << "Closed pipe, closing program. Goodbye...\n";
    return 0;
}
