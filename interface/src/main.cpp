#include <cmath>
#include <iostream>
#include <vector>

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

int main() {
    std::vector<std::vector<int>> map(CELLS, std::vector<int>(CELLS, 0));
    InitWindow(SCREEN_WIDTH, SCREEN_HEIGHT, "AI Digit Recognition");
    SetTargetFPS(60);
    while (!WindowShouldClose()) {
        BeginDrawing();

        ClearBackground(BLACK);

        if (IsMouseButtonDown(MOUSE_LEFT_BUTTON)) handle_mouse_input(&map);
        draw_cell_colors(&map);
        draw_grid();

        EndDrawing();
    }
    CloseWindow();
    return 0;
}
