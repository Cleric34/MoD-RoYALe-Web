# MoD-RoYALe — Simple Architecture Flow

## How It Works (Big Picture)

```mermaid
flowchart TD
    A[Phone Screen via USB / Practice Arena] --> B[Read Board, Elixir & Cards]
    B --> C[AI Eyes: Scan 18x32 Arena]
    B --> D[AI Memory: Remember Last Few Seconds]
    C --> E[Pick Card or Wait + Where to Drop]
    D --> E
    B --> F[Opponent Clone: Track 8 Enemy Cards]
    E --> G[Test Top 3-5 Moves Ahead of Time]
    F --> G
    G -->|Best Move| H[Tap Card & Tile on Phone]
    G --> I[Live Dashboard: Heatmap & Win Rate]
```

---

## Step-by-Step (Plain English)

1. **Look at the Game (Every `0.5s`):**
   - During **practice**, our fast Python arena runs hundreds of games per minute.
   - During **live play**, `scrcpy` mirrors your Android phone screen over USB.

2. **Understand What’s Happening:**
   - We turn the screen into a simple **`18×32` chessboard** (showing your troops, enemy troops, towers, and which way they’re moving), plus your **elixir** and **4 cards in hand**.

3. **Think & Remember (`1.14M`-Param Brain, Trained From Scratch):**
   - **Eyes (CNN):** Spots threats like *"Giant walking toward the left tower."*
   - **Memory (GRU):** Remembers what happened a second ago so it knows troop speed and direction.
   - **Decision:** Chooses **Card 1–4** (and where to drop it) OR **`Wait`** to save elixir.

4. **Opponent Clone & "What-If" Check:**
   - As the opponent plays, we track all **8 of their cards** and their cycle.
   - Before dropping a card, the AI quickly tests its **top 3–5 move options** a few seconds into the future and picks the one that saves the most tower HP or deals the most damage.

5. **Play & Show on Dashboard:**
   - Sends the tap to your phone via `adb` (~40–60ms total) and updates the **live placement heatmap** and **win-rate chart** on the dashboard.
