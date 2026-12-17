package jp.xenios.emulator;

// Values match the launcher choice lists. Store the native value, so adding
// options doesn't change existing selections. -1 delegates to the profile.
enum GameVideoSetting {
    FRAME_LIMIT("frame_limit:", -1, 30, 60, 0),
    SHADING("shading:", -1, 0, 1, 11, 12);

    private final String prefix;
    private final int[] choices;

    GameVideoSetting(String prefix, int... choices) {
        this.prefix = prefix;
        this.choices = choices;
    }

    String key(String gamePath) {
        return prefix + gamePath;
    }

    int indexOf(int value) {
        for (int i = 0; i < choices.length; ++i) {
            if (choices[i] == value) {
                return i;
            }
        }
        return 0;
    }

    int valueAt(int index) {
        return choices[index];
    }
}
