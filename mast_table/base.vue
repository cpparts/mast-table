<template>
  <v-container fluid class="base-mast-table">
    <div class="base-mast-table-toolbar">
      <v-btn
        :style="{
          backgroundColor: filter_tray_open
            ? 'transparent'
            : 'light-dark(#b4dbe9, #013b4d)'
        }"
        @click="filter_tray_open = !filter_tray_open"
      >
        {{ 'Filters' }}
        <v-icon>
          {{ filter_tray_open ? 'mdi-chevron-left' : 'mdi-chevron-right' }}
        </v-icon>
      </v-btn>

      <div v-if="show_if_empty || items.length">
        <v-col style="max-width: 400px;">
          <v-select
            v-model="headers_visible"
            :items="headers_avail"
            item-title="title"
            item-value="key"
            label="Display columns"
            multiple
            density="compact"
            hide-details
            class="column-select"
            bg-color="transparent"
            :menu-props="{ contentClass: 'base-mast-column-menu' }"
          >
            <template v-slot:selection="{ index }">
              <span v-if="index === 0">
                ({{ headers_visible.length }} of {{ headers_avail.length }} columns displayed)
              </span>
            </template>
            <template v-slot:prepend-item>
              <v-list-item
                class="select-all-item"
                density="compact"
                ripple
                @mousedown.prevent
                @click="
                  headers_visible.length < headers_avail.length
                    ? headers_visible = [...headers_avail]
                    : headers_visible = []
                "
              >
                <div class="select-all-content">
                  <v-icon size="24">
                    {{ headers_visible.length == headers_avail.length ? 'mdi-close-box' : headers_visible.length ? 'mdi-minus-box' : 'mdi-checkbox-blank-outline' }}
                  </v-icon>
                  <span>
                    {{ headers_visible.length < headers_avail.length ? "Select All" : "Clear All" }}
                  </span>
                </div>
              </v-list-item>
              <v-divider></v-divider>
            </template>
          </v-select>
        </v-col>
      </div>

      <v-menu v-model="menu_open" :close-on-content-click="false">
        <template v-slot:activator="{ props }">
          <v-btn
            v-bind="props"
            icon="mdi-menu"
            variant="text"
          />
        </template>

        <v-card class="base-mast-settings-menu" min-width="300">
          <v-switch
            v-model="show_tooltips"
            label="Show column definition on hover"
            color="#00617e"
            hide-details
          />
        </v-card>
      </v-menu>

      <div v-if="mission == 'list_products' && enable_load_in_app">
        <v-tooltip location="top">
        <template v-slot:activator="{ props }">
          <v-btn
            v-bind="props"
            :disabled="selected_rows.length === 0"
            class="open-in elevation-1"
            @click="open_selected_rows_in_aladin"
            ><v-icon>mdi-open-in-app</v-icon>aladin</v-btn>
          </template>
          <div style="text-align: center;">Download, open selected products in<br />mast-aladin. If not visible, call:<br />import mast_aladin;<br />mast_aladin.gca().show()</div>
        </v-tooltip>

        <v-tooltip location="top">
        <template v-slot:activator="{ props }">
          <v-btn
            v-bind="props"
            :disabled="selected_rows.length === 0"
            class="open-in elevation-1"
            @click="open_selected_rows_in_jdaviz"
            ><v-icon>mdi-open-in-app</v-icon>jdaviz</v-btn>
          </template>
          <div style="text-align: center;">Download, open selected products in<br />jdaviz. If not visible, call:<br />import jdaviz; jdaviz.show()</div>
        </v-tooltip>
      </div>
    </div>

    <v-data-table-server
      :headers="headers.filter(h => headers_visible.includes(h.key))"
      :items="items"
      :items-length="server_items_length"
      :item-value="item_key"
      v-model:items-per-page="items_per_page"
      v-model:sort-by="sort_by"
      :items-per-page-options="[
        { value: 5, title: '5' },
        { value: 10, title: '10' },
        { value: 15, title: '15' },
        { value: -1, title: 'All' }
      ]"
      :show-select="show_rowselect"
      :footer-props="{ 'itemsPerPageText': 'Items per page:' }"
      v-model="selected_rows"
      v-model:options="table_options"
      class="base-mast-data-table elevation-2"
      density="compact"
      fixed-header
      fixed-footer
    >
      <template #header.data-table-select>
        <div class="d-flex align-center">
          <v-checkbox-btn
            :model-value="server_items_length > 0 && selected_rows.length === server_items_length"
            :indeterminate="selected_rows.length > 0 && selected_rows.length < server_items_length"
            @click.stop.prevent="select_page(!(items.length > 0 && items.every(item => selected_rows.includes(item._unique_row_index))))"
          />
          <v-menu location="bottom start">
            <template #activator="{ props }">
              <v-btn
                v-bind="props"
                icon="mdi-menu-down"
                size="x-small"
                variant="text"
                density="compact"
                class="ml-n2"
              />
            </template>

            <v-list density="compact">
              <v-list-item title="Select Page" @click="select_page(true)" />
              <v-list-item title="Select All" @click="select_all(true)" />
              <v-list-item title="Deselect Page" @click="select_page(false)" />
              <v-list-item title="Deselect All" @click="select_all(false)" />
            </v-list>
          </v-menu>
        </div>
      </template>

      <template
        v-for="header in headers.filter(h => headers_visible.includes(h.key))"
        v-slot:[`header.${header.key}`]="{
          column,
          toggleSort,
          getSortIcon,
          isSorted
        }"
      >
        <div
          class="mast-header-cell"
          :class="{ 'mast-header-cell--sortable': column.sortable !== false }"
          @click="toggleSort(column)"
        >
          <v-tooltip
            v-if="show_tooltips && header.description"
            location="top"
          >
            <template v-slot:activator="{ props }">
              <span v-bind="props" class="mast-header-title">
                <strong>{{ column.title }}</strong>
              </span>
            </template>

            <div style="max-width: 300px">
              <strong>{{ column.title }}</strong>: {{ header.description }}
            </div>
          </v-tooltip>

          <span v-else class="mast-header-title">
            <strong>{{ column.title }}</strong>
          </span>

          <v-icon
            v-if="column.sortable !== false"
            class="mast-header-sort"
            :class="{ 'mast-header-sort--active': isSorted(column) }"
            size="16"
          >
            {{ getSortIcon(column) }}
          </v-icon>
        </div>
      </template>
    </v-data-table-server>
  </v-container>
</template>


<style scoped>
.base-mast-table-toolbar {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 12px;
}

.column-select {
  min-width: 300px;
  max-width: 400px;
}

/* header */
.base-mast-data-table.v-table--fixed-header :deep(th.v-data-table__th) {
  background-color: light-dark(#b4dbe9, #013b4d);
  color: light-dark(black, white);
}
.base-mast-data-table :deep(thead tr) {
  background-color: light-dark(#b4dbe9, #013b4d);
}

/* sortable column icons */
.mast-header-cell {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  cursor: pointer;
}
.mast-header-title {
  display: inline-flex;
  align-items: center;
}
.mast-header-sort {
  opacity: 0;
  transition: opacity 0.15s;
}
.mast-header-cell:hover .mast-header-sort {
  opacity: 0.38;
}
.mast-header-sort--active {
  opacity: 1;
}

/* alternating rows */
:deep(.base-mast-data-table .v-data-table__tr:nth-child(even)) {
  background: light-dark(#f1f2f7, black);
}
:deep(.base-mast-data-table .v-data-table__tr:nth-child(odd)) {
  background: light-dark(white, #172a32);
}

/* selected */
:deep(.base-mast-data-table tbody tr:has(.v-selection-control--dirty)) td {
  background-color: #bdf0fd;
  color: black;
}

/* footer */
:deep(.base-mast-data-table .v-data-table-footer) {
  background-color: light-dark(#b4dbe9, #013b4d);
  color: light-dark(black, white);
}
:deep(.base-mast-data-table .v-data-table-footer .v-field) {
  background-color: light-dark(#b4dbe9, #013b4d);
}
:deep(.base-mast-data-table .v-data-table-footer .v-field__input),
:deep(.base-mast-data-table .v-data-table-footer .v-label) {
  color: light-dark(black, white);
}
:deep(.base-mast-data-table .v-data-table-footer .v-btn) {
  color: light-dark(black, white);
}
:deep(.base-mast-data-table .v-data-table-footer .items-per-page-options) {
  color: light-dark(black, white);
}

/* reducing whitespace between rows */
/* compact body rows */
:deep(.base-mast-data-table tbody .v-data-table__td) {
  white-space: nowrap;
  padding-top: 0;
  padding-bottom: 0;
  height: 24px;
  line-height: 1;
}
/* make selection control fit the row */
:deep(.base-mast-data-table tbody .v-selection-control) {
  min-height: 24px;
  height: 24px;
}
:deep(.base-mast-data-table tbody .v-selection-control__wrapper) {
  height: 24px;
  width: 24px;
}
/* don't let checkbox's internal input create extra space */
:deep(.base-mast-data-table tbody .v-selection-control__input) {
  height: 24px;
  width: 24px;
}

/* reducing footer whitespace */
/* compact table footer */
:deep(.base-mast-data-table .v-data-table-footer) {
  min-height: 45px;
  height: 45px;
  padding-top: 0;
  padding-bottom: 0;
}
/* compact items-per-page select */
:deep(.base-mast-data-table .v-data-table-footer .v-field) {
  min-height: 28px;
  height: 28px;
}
:deep(.base-mast-data-table .v-data-table-footer .v-field__input) {
  min-height: 28px;
  padding-top: 0;
  padding-bottom: 0;
}
:deep(.base-mast-data-table .v-data-table-footer .v-select) {
  height: 28px;
}

/* select/clear columns */
.select-all-item {
  min-height: 36px;
  padding: 0 20px;
}

/* sticky selection column */
/* sticky header cell */
.base-mast-data-table :deep(th.v-data-table__th:first-child) {
  position: sticky;
  left: 0;
  z-index: 3;
  background-color: light-dark(#b4dbe9, #013b4d);
  box-shadow:
    inset -1px 0 0 rgba(var(--v-border-color), var(--v-border-opacity)),
    inset 0 -1px 0 rgba(var(--v-border-color), var(--v-border-opacity));
}
/* sticky body cells */
.base-mast-data-table :deep(tbody tr td:first-child) {
  position: sticky;
  left: 0;
  background-color: rgb(var(--v-theme-surface));
  box-shadow: inset -1px 0 0 rgba(var(--v-border-color), var(--v-border-opacity));
}
/* center-aligned selection boxes */
.base-mast-data-table :deep(tbody tr td:first-child > *) {
  display: flex;
  justify-content: center;
  align-items: center;
}
/* alternating rows coloring */
.base-mast-data-table :deep(tbody tr:nth-child(even) td:first-child) {
  background: light-dark(#f1f2f7, black);
}
.base-mast-data-table :deep(tbody tr:nth-child(odd) td:first-child) {
  background: light-dark(white, #172a32);
}
/* selected rows coloring */
.base-mast-data-table :deep(tbody tr:has(.v-selection-control--dirty) td:first-child) {
  background-color: #bdf0fd;
  color: black;
}

/* set table max-height so it's flexible for short tables and reasonably tall for long tables */
.base-mast-data-table :deep(.v-table__wrapper) {
  max-height: calc(100vh - 250px);
}

</style>

<style>
/* column menu */
.base-mast-column-menu .v-list {
  padding: 4px 0;
}
.base-mast-column-menu .v-list-item {
  min-height: 32px;
  height: 32px;
  padding: 0 12px;
}
.base-mast-column-menu .v-list-item__content {
  padding: 0;
}
.base-mast-column-menu .v-list-item__prepend {
  padding: 0;
}
.base-mast-column-menu .v-list-item__append {
  padding: 0;
}

/* column menu select/clear all */
.base-mast-column-menu .select-all-item {
  min-height: 32px;
  height: 32px;
  padding: 0 12px;
}
.base-mast-column-menu .select-all-content {
  display: flex;
  align-items: center;
  width: 100%;
  white-space: nowrap;
  gap: 0;
}
.base-mast-column-menu .select-all-content .v-icon {
  flex: 0 0 40px;
  width: 40px;
}
.base-mast-column-menu .select-all-content > span {
  margin-left: 0;
}

/* open-in buttons */
.open-in {
  background-color: light-dark(#b4dbe8, #00617e);
  margin-left: 0.5em;
  width: 7em;
}
.open-in:not(:disabled):hover {
  background-color: light-dark(#b4dbe8, #00617e);
  color: light-dark(black, white);
}
.open-in:disabled {
  background-color: light-dark(#e0e0e0, #424242);
  color: light-dark(black, white);
  opacity: 0.6;
}

/* defintions toggle menu */
.base-mast-settings-menu {
  padding: 8px 12px;
  overflow: visible;
}
.base-mast-settings-menu .v-switch {
  overflow: visible;
}
</style>
